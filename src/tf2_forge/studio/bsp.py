"""Read-only Source BSP v20 parser (LZMA aware). Used on Valve reference maps and on our own output."""

import io
import re
import struct
import zipfile

import numpy as np

from tf2_forge.bsp import decompress_lump_if_lzma as _lzma

LUMP = {
    "ENTITIES": 0,
    "PLANES": 1,
    "TEXDATA": 2,
    "VERTEXES": 3,
    "VISIBILITY": 4,
    "NODES": 5,
    "TEXINFO": 6,
    "FACES": 7,
    "LIGHTING": 8,
    "OCCLUSION": 9,
    "LEAFS": 10,
    "FACEIDS": 11,
    "EDGES": 12,
    "SURFEDGES": 13,
    "MODELS": 14,
    "WORLDLIGHTS": 15,
    "LEAFFACES": 16,
    "LEAFBRUSHES": 17,
    "BRUSHES": 18,
    "BRUSHSIDES": 19,
    "AREAS": 20,
    "AREAPORTALS": 21,
    "DISPINFO": 26,
    "ORIGINALFACES": 27,
    "PHYSDISP": 28,
    "PHYSCOLLIDE": 29,
    "VERTNORMALS": 30,
    "VERTNORMALINDICES": 31,
    "DISP_LIGHTMAP_ALPHAS": 32,
    "DISP_VERTS": 33,
    "DISP_LIGHTMAP_SAMPLE_POSITIONS": 34,
    "GAME_LUMP": 35,
    "LEAFWATERDATA": 36,
    "PRIMITIVES": 37,
    "PRIMVERTS": 38,
    "PRIMINDICES": 39,
    "PAKFILE": 40,
    "CLIPPORTALVERTS": 41,
    "CUBEMAPS": 42,
    "TEXDATA_STRING_DATA": 43,
    "TEXDATA_STRING_TABLE": 44,
    "OVERLAYS": 45,
    "LEAFMINDISTTOWATER": 46,
    "FACE_MACRO_TEXTURE_INFO": 47,
    "DISP_TRIS": 48,
    "PHYSCOLLIDESURFACE": 49,
    "LEAF_AMBIENT_INDEX_HDR": 51,
    "LEAF_AMBIENT_INDEX": 52,
    "LIGHTING_HDR": 53,
    "WORLDLIGHTS_HDR": 54,
    "LEAF_AMBIENT_LIGHTING_HDR": 55,
    "LEAF_AMBIENT_LIGHTING": 56,
    "FACES_HDR": 58,
}


def parse_entities(text):
    """Entity lump -> list of list[(key, value)] preserving duplicate output keys."""
    ents = []
    cur = None
    for m in re.finditer(r'\{|\}|"([^"]*)"\s*"([^"]*)"', text):
        t = m.group(0)
        if t == "{":
            cur = []
        elif t == "}":
            ents.append(cur)
            cur = None
        elif cur is not None:
            cur.append((m.group(1), m.group(2)))
    return ents


class Ent(dict):
    """dict of the first value for each key, `.kv` holds every pair in order."""

    def __init__(self, kv):
        super().__init__()
        self.kv = kv
        for k, v in kv:
            self.setdefault(k.lower(), v)

    @property
    def cls(self):
        return self.get("classname", "")

    @property
    def origin(self):
        return tuple(float(x) for x in self.get("origin", "0 0 0").split())


class BSP:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.raw = f.read()
        ident, self.version = struct.unpack_from("<4sI", self.raw, 0)
        if ident != b"VBSP":
            raise ValueError("Not a Source BSP")
        self.dir = [struct.unpack_from("<III4s", self.raw, 8 + i * 16) for i in range(64)]
        self.revision = struct.unpack_from("<I", self.raw, 8 + 64 * 16)[0]
        self._cache = {}

    def lump(self, name):
        i = LUMP[name] if isinstance(name, str) else name
        if i not in self._cache:
            off, ln, _ver, _cc = self.dir[i]
            self._cache[i] = _lzma(self.raw[off : off + ln])
        return self._cache[i]

    def lump_version(self, name):
        return self.dir[LUMP[name]][2]

    def entities(self):
        txt = self.lump("ENTITIES").decode("latin-1").rstrip("\0")
        return [Ent(kv) for kv in parse_entities(txt)]

    def arr(self, name, dtype):
        d = self.lump(name)
        dt = np.dtype(dtype)
        return np.frombuffer(d[: len(d) // dt.itemsize * dt.itemsize], dtype=dt)

    # --- typed lumps -----------------------------------------------------
    def planes(self):
        return self.arr("PLANES", [("n", "<f4", 3), ("d", "<f4"), ("t", "<i4")])

    def vertexes(self):
        return self.arr("VERTEXES", ("<f4", 3))

    def edges(self):
        return self.arr("EDGES", ("<u2", 2))

    def surfedges(self):
        return self.arr("SURFEDGES", "<i4")

    def faces(self, hdr=False):
        return self.arr(
            "FACES_HDR" if hdr else "FACES",
            [
                ("planenum", "<u2"),
                ("side", "u1"),
                ("onnode", "u1"),
                ("firstedge", "<i4"),
                ("numedges", "<i2"),
                ("texinfo", "<i2"),
                ("dispinfo", "<i2"),
                ("fogvol", "<i2"),
                ("styles", "u1", 4),
                ("lightofs", "<i4"),
                ("area", "<f4"),
                ("lmmins", "<i4", 2),
                ("lmsize", "<i4", 2),
                ("origface", "<i4"),
                ("numprims", "<u2"),
                ("firstprim", "<u2"),
                ("smoothing", "<u4"),
            ],
        )

    def texinfo(self):
        return self.arr("TEXINFO", [("tv", "<f4", (2, 4)), ("lv", "<f4", (2, 4)), ("flags", "<i4"), ("texdata", "<i4")])

    def texdata(self):
        return self.arr(
            "TEXDATA",
            [("refl", "<f4", 3), ("name", "<i4"), ("w", "<i4"), ("h", "<i4"), ("vw", "<i4"), ("vh", "<i4")],
        )

    def texnames(self):
        tbl = self.arr("TEXDATA_STRING_TABLE", "<i4")
        s = self.lump("TEXDATA_STRING_DATA")
        out = []
        for o in tbl:
            e = s.index(b"\0", o)
            out.append(s[o:e].decode("latin-1"))
        return out

    def models(self):
        return self.arr(
            "MODELS",
            [
                ("mins", "<f4", 3),
                ("maxs", "<f4", 3),
                ("origin", "<f4", 3),
                ("headnode", "<i4"),
                ("firstface", "<i4"),
                ("numfaces", "<i4"),
            ],
        )

    def brushes(self):
        return self.arr("BRUSHES", [("firstside", "<i4"), ("numsides", "<i4"), ("contents", "<i4")])

    def brushsides(self):
        return self.arr("BRUSHSIDES", [("planenum", "<u2"), ("texinfo", "<i2"), ("dispinfo", "<i2"), ("bevel", "<i2")])

    def leafs(self):
        ver = self.lump_version("LEAFS")
        f = [
            ("contents", "<i4"),
            ("cluster", "<i2"),
            ("areaflags", "<i2"),
            ("mins", "<i2", 3),
            ("maxs", "<i2", 3),
            ("firstleafface", "<u2"),
            ("numleaffaces", "<u2"),
            ("firstleafbrush", "<u2"),
            ("numleafbrushes", "<u2"),
            ("waterdata", "<i2"),
        ]
        if ver == 0:
            f += [("amb", "u1", 24)]
        f += [("pad", "<i2")]
        return self.arr("LEAFS", f)

    def nodes(self):
        return self.arr(
            "NODES",
            [
                ("planenum", "<i4"),
                ("children", "<i4", 2),
                ("mins", "<i2", 3),
                ("maxs", "<i2", 3),
                ("firstface", "<u2"),
                ("numfaces", "<u2"),
                ("area", "<i2"),
                ("pad", "<i2"),
            ],
        )

    def dispinfo(self):
        d = self.lump("DISPINFO")
        out = []
        for i in range(len(d) // 176):
            b = i * 176
            sp = struct.unpack_from("<3f", d, b)
            vs, ts, power, _mintess = struct.unpack_from("<4i", d, b + 12)
            _smooth, contents = struct.unpack_from("<fI", d, b + 28)
            mapface = struct.unpack_from("<H", d, b + 36)[0]
            lms, lmp = struct.unpack_from("<ii", d, b + 40)
            out.append(
                {
                    "start": sp,
                    "vert_start": vs,
                    "tri_start": ts,
                    "power": power,
                    "contents": contents,
                    "mapface": mapface,
                    "lm_alpha": lms,
                    "lm_pos": lmp,
                }
            )
        return out

    def dispverts(self):
        return self.arr("DISP_VERTS", [("vec", "<f4", 3), ("dist", "<f4"), ("alpha", "<f4")])

    def displacement_grids(
        self,
        *,
        xy_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Reconstruct displaced world-space vertex grids `(W, lo, hi)` for each displacement tile.

        `W` has shape `(n, n, 3)` in float64 world coordinates; `lo` and `hi` are its 3D AABB.
        Optional `xy_bounds=((min_x, min_y), (max_x, max_y))` pre-filters base faces in XY only
        (never by flat base Z, since sculpted vertices can rise hundreds of HU above the base).
        """
        disps = self.dispinfo()
        if not disps:
            return []
        DV = self.dispverts()
        F = self.faces()
        V = self.vertexes()
        E = self.edges()
        S = self.surfedges()
        out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for d in disps:
            f = F[d["mapface"]]
            P = self.face_verts(f, V, E, S).astype(np.float64)
            if len(P) < 4:
                continue
            if xy_bounds is not None:
                (bx0, by0), (bx1, by1) = xy_bounds
                if P[:, 0].max() < bx0 or P[:, 0].min() > bx1 or P[:, 1].max() < by0 or P[:, 1].min() > by1:
                    continue
            s_pt = np.array(d["start"], dtype=np.float64)
            k = int(np.linalg.norm(P - s_pt, axis=1).argmin())
            P = np.roll(P, -k, axis=0)
            n = 2 ** d["power"] + 1
            dv = DV[d["vert_start"] : d["vert_start"] + n * n]
            t = np.linspace(0.0, 1.0, n)
            vv, uu = np.meshgrid(t, t, indexing="ij")
            uu, vv = uu.ravel()[:, None], vv.ravel()[:, None]
            base = (P[0] * (1.0 - vv) + P[1] * vv) * (1.0 - uu) + (P[3] * (1.0 - vv) + P[2] * vv) * uu
            W = (base + dv["vec"].astype(np.float64) * dv["dist"].astype(np.float64)[:, None]).reshape(n, n, 3)
            out.append((W, W.reshape(-1, 3).min(0), W.reshape(-1, 3).max(0)))
        return out

    def game_lumps(self):
        d = self.lump("GAME_LUMP")
        if not d:
            return {}
        n = struct.unpack_from("<i", d, 0)[0]
        out = {}
        for i in range(n):
            gid, flags, ver, off, ln = struct.unpack_from("<iHHii", d, 4 + i * 16)
            blob = _lzma(self.raw[off:]) if flags & 1 else self.raw[off : off + ln]
            out[struct.pack(">i", gid).decode("latin-1")] = (ver, blob)
        return out

    def static_props(self):
        gl = self.game_lumps()
        if "sprp" not in gl:
            return [], []
        _ver, d = gl["sprp"]
        p = 0
        n = struct.unpack_from("<i", d, p)[0]
        p += 4
        names = []
        for i in range(n):
            names.append(d[p : p + 128].split(b"\0")[0].decode("latin-1"))
            p += 128
        nl = struct.unpack_from("<i", d, p)[0]
        p += 4 + nl * 2
        np_ = struct.unpack_from("<i", d, p)[0]
        p += 4
        if np_ == 0:
            return names, []
        size = (len(d) - p) // np_
        props = []
        for i in range(np_):
            b = p + i * size
            ox, oy, oz, ax, ay, az, t, fl, lc, solid, flags = struct.unpack_from("<6fHHHBB", d, b)
            if size == 72:  # version 10: the flags moved to the end, the old byte is padding
                flags = struct.unpack_from("<I", d, b + 64)[0]
            skin, fmin, fmax, lx, ly, lz = struct.unpack_from("<i5f", d, b + 32)
            props.append(
                {
                    "origin": (ox, oy, oz),
                    "angles": (ax, ay, az),
                    "model": names[t],
                    "solid": solid,
                    "flags": flags,
                    "skin": skin,
                    "fade": (fmin, fmax),
                    "light": (lx, ly, lz),
                    "firstleaf": fl,
                    "leafcount": lc,
                }
            )
        return names, props

    def pak(self):
        d = self.lump("PAKFILE")
        try:
            return zipfile.ZipFile(io.BytesIO(d))
        except zipfile.BadZipFile:
            return None

    # --- helpers ----------------------------------------------------------
    def face_verts(self, f, V=None, E=None, S=None):
        V = self.vertexes() if V is None else V
        E = self.edges() if E is None else E
        S = self.surfedges() if S is None else S
        se = S[f["firstedge"] : f["firstedge"] + f["numedges"]]
        idx = np.where(se >= 0, E[np.abs(se), 0], E[np.abs(se), 1])
        return V[idx]
