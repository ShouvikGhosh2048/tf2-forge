"""Player-hull walk graph of a compiled map.

Sweep modeled brushes, clips, movers, prop hulls and terrain with a 48 x 48 footprint.
Link traversable height ranges in neighbouring 16-unit columns for steps, crouch jumps,
drops and swimming. The graph approximates player traversal without running TF2.
"""

import collections
import itertools
import math
import os
import struct

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import ConvexHull, QhullError

from .files import ASSET_ERRORS

G = 16  # grid pitch
HALF, CROUCH, STAND = 24, 62, 82
STEP, JUMP, CJUMP = 18, 45, 72
RUN = 300.0
SOLID = 0x1 | 0x2 | 0x8 | 0x4000 | 0x10000  # solid, window, grate, moveable, player clip
WATER = 0x20
IVP = 39.3700787


# -- prop collision ---------------------------------------------------------------------------------------------------------
def phy_pieces(data):
    """Convex pieces (vertex arrays in model space) of the first solid of a .phy file."""
    hs, _, n, _ = struct.unpack_from("<4i", data, 0)
    if n < 1:
        return []
    base = hs + 4 + 28  # size field and compact surface header
    root = base + struct.unpack_from("<i", data, base + 32)[0]
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        right, led = struct.unpack_from("<ii", data, p)
        if right == 0:
            q = p + led
            off, _, _, tris, _ = struct.unpack_from("<iIIhh", data, q)
            ids = set()
            for t in range(tris):
                for e in range(3):
                    ids.add(struct.unpack_from("<I", data, q + 16 + 16 * t + 4 + 4 * e)[0] & 0xFFFF)
            P = np.array([struct.unpack_from("<3f", data, q + off + 16 * i) for i in sorted(ids)])
            out.append(np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1) * IVP)
        else:
            todo += [p + 28, p + right]
    return out


def angle_matrix(pitch, yaw, roll):
    p, y, r = (math.radians(a) for a in (pitch, yaw, roll))
    sp, cp, sy, cy, sr, cr = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    return np.array(
        [
            [cp * cy, sp * sr * cy - cr * sy, sp * cr * cy + sr * sy],
            [cp * sy, sp * sr * sy + cr * cy, sp * cr * sy - sr * cy],
            [-sp, sr * cp, cr * cp],
        ]
    )


# -- brushes ------------------------------------------------------------------------------------------------------------------
class Brushes:
    """Vertices of every brush, per model."""

    def __init__(self, bsp):
        self.b, self.s, self.p = bsp.brushes(), bsp.brushsides(), bsp.planes()
        self.nodes, self.leafs, self.lb = bsp.nodes(), bsp.leafs(), bsp.arr("LEAFBRUSHES", "<u2")
        self.models = bsp.models()
        self.cache = {}
        self.disp = {int(s["planenum"]) for s in ()}

    def of_model(self, m):
        out, todo = set(), [int(self.models[m]["headnode"])]
        while todo:
            n = todo.pop()
            if n < 0:
                leaf = self.leafs[-1 - n]
                out.update(self.lb[leaf["firstleafbrush"] : leaf["firstleafbrush"] + leaf["numleafbrushes"]].tolist())
            else:
                todo += [int(c) for c in self.nodes[n]["children"]]
        return sorted(out)

    def verts(self, i):
        if i in self.cache:
            return self.cache[i]
        b = self.b[i]
        s = self.s[b["firstside"] : b["firstside"] + b["numsides"]]
        s = s[s["bevel"] == 0]
        N, D = self.p["n"][s["planenum"]].astype(float), self.p["d"][s["planenum"]].astype(float)
        ax = np.abs(N).max(1) > 0.99999
        if ax.all() and len(N) == 6:
            lo, hi = np.zeros(3), np.zeros(3)
            for n, d in zip(N, D):
                k = int(np.abs(n).argmax())
                if n[k] > 0:
                    hi[k] = d
                else:
                    lo[k] = -d
            r = ("box", lo, hi)
        else:
            T = np.array(list(itertools.combinations(range(len(N)), 3)))
            A, B = N[T], D[T]
            det = np.linalg.det(A)
            ok = np.abs(det) > 1e-5
            X = np.linalg.solve(A[ok], B[ok][:, :, None])[:, :, 0] if ok.any() else np.zeros((0, 3))
            X = X[(X @ N.T <= D + 0.02).all(1)]
            r = ("hull", np.unique(np.round(X, 3), axis=0), None) if len(X) >= 4 else None
        self.cache[i] = r
        return r


class WalkStaticCache:
    """Reusable static-geometry sweep (world brushes, displacements, static props) for one BSP."""

    def __init__(self, x0, y0, nx, ny, B, col, lo, hi, nz, src, names, water):
        self.x0, self.y0 = x0, y0
        self.nx, self.ny = nx, ny
        self.B = B
        self.col = list(col)
        self.lo = list(lo)
        self.hi = list(hi)
        self.nz = list(nz)
        self.src = list(src)
        self.names = list(names)
        self.water = list(water)


# -- graph ----------------------------------------------------------------------------------------------------------------------
class Walk:
    def __init__(self, sim, props=True, open_doors=True, skip=(), rect=None, *, fs=None, static_cache=None):
        self.fs = fs
        self.sim, self.bsp = sim, sim.bsp
        if static_cache is not None:
            self.B = B = static_cache.B
            self.x0, self.y0 = static_cache.x0, static_cache.y0
            self.nx, self.ny = static_cache.nx, static_cache.ny
            self.col = list(static_cache.col)
            self.lo = list(static_cache.lo)
            self.hi = list(static_cache.hi)
            self.nz = list(static_cache.nz)
            self.src = list(static_cache.src)
            self.names = list(static_cache.names)
            self.water = list(static_cache.water)
        else:
            self.water = []
            B = self.B = Brushes(self.bsp)
            ents = self.bsp.entities()
            if rect is None:
                rect = self._default_rect(self.bsp, ents)
            self.x0, self.y0 = math.floor(rect[0] / G) * G, math.floor(rect[1] / G) * G
            self.nx, self.ny = max(1, int((rect[2] - self.x0) / G) + 1), max(1, int((rect[3] - self.y0) / G) + 1)
            self.col, self.lo, self.hi, self.nz, self.src = [], [], [], [], []
            self.names = []
            self._load_static(props=props)
        # brush entities in the simulated state
        for n in sim.nodes:
            m = n.e.get("model", "")
            if not m.startswith("*") or not sim.solid(n):
                continue
            if n.cls == "func_water_analog":
                M = sim.matrix(n)
                for i in B.of_model(int(m[1:])):
                    v = B.verts(i)
                    if v and v[0] == "box":
                        o = np.array(n.e.origin) if "origin" in n.e else np.zeros(3)
                        d = o + (M[:3, 3] if M is not None else 0)
                        self.water.append((v[1] + d, v[2] + d, n.name))
                continue
            if n.cls not in (
                "func_brush",
                "func_door",
                "func_door_rotating",
                "func_movelinear",
                "func_breakable",
                "func_wall",
                "func_lod",
                "func_detail",
                "func_physbox",
            ):
                continue
            if any(n.name.startswith(s) for s in skip if s):
                continue
            if open_doors and n.cls in ("func_door", "func_door_rotating") and self.is_spawn_door(n):
                continue
            M = sim.matrix(n)
            o = np.array(n.e.origin) if "origin" in n.e else np.zeros(3)
            for i in B.of_model(int(m[1:])):
                v = B.verts(i)
                if v is None or not int(B.b[i]["contents"]) & SOLID:
                    continue
                self.sweep(self.moved(v, o, M), n.name or n.cls)
        if props:
            self._load_dynamic_props()
        self.finish()

    @staticmethod
    def _default_rect(bsp, ents):
        pts = [
            e.origin
            for e in ents
            if e.cls
            in (
                "info_player_teamspawn",
                "path_track",
                "item_healthkit_small",
                "item_ammopack_medium",
                "item_healthkit_medium",
            )
        ]
        if pts:
            sp = np.array(pts, float)
            return (sp[:, 0].min() - 1800, sp[:, 1].min() - 1800, sp[:, 0].max() + 1800, sp[:, 1].max() + 1800)
        models = bsp.models()
        if len(models):
            lo, hi = models[0]["mins"].astype(float), models[0]["maxs"].astype(float)
            return (lo[0], lo[1], hi[0], hi[1])
        return (-1024.0, -1024.0, 1024.0, 1024.0)

    @classmethod
    def build_static_cache(cls, bsp, *, props=True, rect=None, fs=None):
        """Pre-sweep world brushes, displacements, and static props once for reuse across stages."""
        inst = object.__new__(cls)
        inst.fs = fs
        inst.bsp = bsp
        inst.sim = None
        inst.water = []
        inst.B = Brushes(bsp)
        ents = bsp.entities()
        if rect is None:
            rect = cls._default_rect(bsp, ents)
        inst.x0, inst.y0 = math.floor(rect[0] / G) * G, math.floor(rect[1] / G) * G
        inst.nx, inst.ny = max(1, int((rect[2] - inst.x0) / G) + 1), max(1, int((rect[3] - inst.y0) / G) + 1)
        inst.col, inst.lo, inst.hi, inst.nz, inst.src = [], [], [], [], []
        inst.names = []
        inst._load_static(props=props)
        return WalkStaticCache(
            inst.x0,
            inst.y0,
            inst.nx,
            inst.ny,
            inst.B,
            inst.col,
            inst.lo,
            inst.hi,
            inst.nz,
            inst.src,
            inst.names,
            inst.water,
        )

    def _load_static(self, *, props=True):
        B = self.B
        world = B.of_model(0)
        boxes = [B.verts(i) for i in world]
        for i, v in zip(world, boxes):
            c = int(B.b[i]["contents"])
            if v is None:
                continue
            if c & WATER and v[0] == "box":
                self.water.append((v[1], v[2], "world"))
            elif c & SOLID:
                self.sweep(v, "clip" if c & 0x10000 and not c & 1 else "world")
        self.load_disps()
        if props:
            self._load_static_props()

    def is_spawn_door(self, n):
        """Doors that open for players or at the end of setup."""
        if n.locked:
            return False
        if not hasattr(self, "_auto"):
            self._auto = set()
            for q in self.sim.nodes:
                if q.cls == "trigger_multiple" and q.alive and q.on:
                    for o in q.out:
                        if o[2] == "open":
                            self._auto.add(o[1])
        return any(n.name == a or (a.endswith("*") and n.name.startswith(a[:-1])) for a in self._auto)

    @staticmethod
    def moved(v, o, M):
        if v[0] == "box":
            if M is None or np.allclose(M[:3, :3], np.eye(3)):
                d = o + (M[:3, 3] if M is not None else 0)
                return ("box", v[1] + d, v[2] + d)
            P = np.array(
                [
                    [(v[1], v[2])[a][0], (v[1], v[2])[b][1], (v[1], v[2])[c][2]]
                    for a in (0, 1)
                    for b in (0, 1)
                    for c in (0, 1)
                ]
            )
        else:
            P = v[1]
        P = P + o
        if M is not None:
            P = P @ M[:3, :3].T + M[:3, 3]
        return ("hull", P, None)

    # -- sweeping ---------------------------------------------------------------------------------------------------------------
    def cells(self, lo, hi):
        e = 0.05
        i0, i1 = math.ceil((lo[0] - HALF + e - self.x0) / G), math.floor((hi[0] + HALF - e - self.x0) / G)
        j0, j1 = math.ceil((lo[1] - HALF + e - self.y0) / G), math.floor((hi[1] + HALF - e - self.y0) / G)
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, self.nx - 1), min(j1, self.ny - 1)
        if i1 < i0 or j1 < j0:
            return None
        grid_i, grid_j = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        return grid_i.ravel(), grid_j.ravel()

    def put(self, grid_i, grid_j, lo, hi, nz, name):
        self.col.append((grid_i * self.ny + grid_j).astype(np.int64))
        self.lo.append(np.broadcast_to(lo, grid_i.shape).astype(np.float64))
        self.hi.append(np.broadcast_to(hi, grid_i.shape).astype(np.float64))
        self.nz.append(np.broadcast_to(nz, grid_i.shape).astype(np.float32))
        if not self.names or self.names[-1] != name:
            self.names.append(name)
        self.src.append(np.full(grid_i.shape, len(self.names) - 1, np.int32))

    def sweep(self, v, name):
        if v[0] == "box":
            c = self.cells(v[1], v[2])
            if c:
                self.put(*c, v[1][2], v[2][2], 1.0, name)
            return
        P = v[1]
        c = self.cells(P.min(0), P.max(0))
        if not c:
            return
        Q = (P[:, None, :] + np.array([[a, b, 0] for a in (-HALF, HALF) for b in (-HALF, HALF)])[None]).reshape(-1, 3)
        try:
            E = np.unique(np.round(ConvexHull(Q).equations, 6), axis=0)
        except (ValueError, QhullError):
            return
        X, Y = self.x0 + c[0] * G, self.y0 + c[1] * G
        hi, lo = np.full(len(X), 1e9), np.full(len(X), -1e9)
        nz = np.ones(len(X))
        ok = np.ones(len(X), bool)
        for a, b, g, d in E:
            r = -d - a * X - b * Y
            if g > 1e-4:
                z = r / g
                m = z < hi - 1e-6
                hi[m], nz[m] = z[m], g
            elif g < -1e-4:
                lo = np.maximum(lo, r / g)
            else:
                ok &= r > 0.05
        ok &= hi > lo + 0.02
        if ok.any():
            self.put(c[0][ok], c[1][ok], lo[ok], hi[ok], nz[ok], name)

    def load_disps(self):
        b = self.bsp
        D, DV, F = b.dispinfo(), b.dispverts(), b.faces()
        V, E, S = b.vertexes(), b.edges(), b.surfedges()
        n_ = b.planes()
        for d in D:
            f = F[d["mapface"]]
            P = b.face_verts(f, V, E, S).astype(float)
            s = np.array(d["start"])
            k = int(np.linalg.norm(P - s, axis=1).argmin())
            P = np.roll(P, -k, axis=0)
            n = 2 ** d["power"] + 1
            dv = DV[d["vert_start"] : d["vert_start"] + n * n]
            t = np.linspace(0, 1, n)
            v, u = np.meshgrid(t, t, indexing="ij")
            u, v = u.ravel()[:, None], v.ravel()[:, None]
            base = (P[0] * (1 - v) + P[1] * v) * (1 - u) + (P[3] * (1 - v) + P[2] * v) * u
            W = base + dv["vec"].astype(float) * dv["dist"].astype(float)[:, None]
            nrm = n_["n"][f["planenum"]]
            if self.cells(W.min(0), W.max(0)) is None:
                continue
            if abs(nrm[2]) < 0.3 or np.ptp(W[:, 2]) > 6 or abs(nrm[2]) < 0.999:
                self.disp_mesh(W.reshape(n, n, 3), nrm=nrm)
            else:
                self.sweep(
                    (
                        "box",
                        np.array([*W[:, :2].min(0), W[:, 2].min() - 16]),
                        np.array([*W[:, :2].max(0), W[:, 2].max()]),
                    ),
                    "ground",
                )

    def disp_mesh(self, W, nrm=None):
        """Uneven terrain: fast vectorized Minkowski sweep of displacement triangles (32 units deep)."""
        pts = W.reshape(-1, 3)
        wmin, wmax = pts.min(0), pts.max(0)
        e = 0.05
        i0 = max(0, math.ceil((wmin[0] - HALF + e - self.x0) / G))
        i1 = min(self.nx - 1, math.floor((wmax[0] + HALF - e - self.x0) / G))
        j0 = max(0, math.ceil((wmin[1] - HALF + e - self.y0) / G))
        j1 = min(self.ny - 1, math.floor((wmax[1] + HALF - e - self.y0) / G))
        if i1 < i0 or j1 < j0:
            return

        if nrm is not None and abs(float(nrm[2])) < 0.3:
            # Steep/vertical cliff displacement: sweep each quad as an oriented 2D slab
            self._disp_vertical(W)
            return

        # Sloped/horizontal terrain: rasterize onto an 8-HU subgrid and apply exact [-HALF, +HALF]^2 max/min window
        sg = G // 2  # 8 HU
        pad = HALF // sg  # 3 cells = 24 HU
        ni, nj = i1 - i0 + 1, j1 - j0 + 1
        snx, sny = (ni - 1) * 2 + 1 + 2 * pad, (nj - 1) * 2 + 1 + 2 * pad
        sx0 = self.x0 + i0 * G - pad * sg
        sy0 = self.y0 + j0 * G - pad * sg

        z_hi = np.full((snx, sny), -1e9, np.float64)
        z_lo = np.full((snx, sny), 1e9, np.float64)
        nz_g = np.ones((snx, sny), np.float32)

        p00 = W[:-1, :-1].reshape(-1, 3)
        p10 = W[1:, :-1].reshape(-1, 3)
        p01 = W[:-1, 1:].reshape(-1, 3)
        p11 = W[1:, 1:].reshape(-1, 3)
        A = np.vstack([p00, p00])
        B = np.vstack([p10, p11])
        C = np.vstack([p11, p01])
        cross = np.cross(B - A, C - A)
        clen = np.linalg.norm(cross, axis=1)
        tnz = np.abs(cross[:, 2]) / np.maximum(clen, 1e-9)
        det = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])

        for k in range(len(A)):
            d = det[k]
            if abs(d) < 1e-3:
                continue
            a, b, c = A[k], B[k], C[k]
            tx0 = max(0, math.floor((min(a[0], b[0], c[0]) - sx0) / sg))
            tx1 = min(snx - 1, math.ceil((max(a[0], b[0], c[0]) - sx0) / sg))
            ty0 = max(0, math.floor((min(a[1], b[1], c[1]) - sy0) / sg))
            ty1 = min(sny - 1, math.ceil((max(a[1], b[1], c[1]) - sy0) / sg))
            if tx1 < tx0 or ty1 < ty0:
                continue
            xs = sx0 + np.arange(tx0, tx1 + 1, dtype=np.float64) * sg
            ys = sy0 + np.arange(ty0, ty1 + 1, dtype=np.float64) * sg
            dx = xs[:, None] - a[0]
            dy = ys[None, :] - a[1]
            inv = 1.0 / d
            u = (dx * (c[1] - a[1]) - dy * (c[0] - a[0])) * inv
            v = ((b[0] - a[0]) * dy - (b[1] - a[1]) * dx) * inv
            inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
            if not inside.any():
                continue
            z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
            sl_hi = z_hi[tx0 : tx1 + 1, ty0 : ty1 + 1]
            sl_lo = z_lo[tx0 : tx1 + 1, ty0 : ty1 + 1]
            sl_nz = nz_g[tx0 : tx1 + 1, ty0 : ty1 + 1]
            better = inside & (z > sl_hi)
            sl_hi[better] = z[better]
            sl_nz[better] = tnz[k]
            lower = inside & (z < sl_lo)
            sl_lo[lower] = z[lower]

        # Also stamp raw vertices so narrow ridges/edges never fall between 8-HU samples
        vi = np.rint((pts[:, 0] - sx0) / sg).astype(np.int64)
        vj = np.rint((pts[:, 1] - sy0) / sg).astype(np.int64)
        vm = (vi >= 0) & (vi < snx) & (vj >= 0) & (vj < sny)
        if vm.any():
            np.maximum.at(z_hi, (vi[vm], vj[vm]), pts[vm, 2])
            np.minimum.at(z_lo, (vi[vm], vj[vm]), pts[vm, 2])

        win = 2 * pad + 1
        whi = sliding_window_view(z_hi, (win, win))[::2, ::2].reshape(ni, nj, win * win)
        wnz = sliding_window_view(nz_g, (win, win))[::2, ::2].reshape(ni, nj, win * win)
        wlo = sliding_window_view(z_lo, (win, win))[::2, ::2].reshape(ni, nj, win * win)
        best_idx = whi.argmax(axis=-1)
        ii, jj = np.indices((ni, nj))
        hi = whi[ii, jj, best_idx]
        nz = wnz[ii, jj, best_idx]
        lo = wlo.min(axis=-1) - 32.0
        ok = (hi > -1e8) & (lo < 1e8) & (hi > lo + 0.02)
        if ok.any():
            gi, gj = np.nonzero(ok)
            self.put(gi + i0, gj + j0, lo[ok], hi[ok], nz[ok], "ground")

    def _disp_vertical(self, W):
        """Vertical cliff displacement: sweep each quad as an exact 2D oriented slab."""
        n = len(W)
        Is, Js, los, his = [], [], [], []
        for i in range(n - 1):
            for j in range(n - 1):
                q = np.array([W[i, j], W[i + 1, j], W[i, j + 1], W[i + 1, j + 1]], dtype=np.float64)
                qmin, qmax = q.min(0), q.max(0)
                c = self.cells(qmin, qmax)
                if c is None:
                    continue
                X = self.x0 + c[0] * G
                Y = self.y0 + c[1] * G
                xy = q[:, :2]
                # Principal horizontal chord across the quad
                d1 = xy[1] - xy[0]
                d2 = xy[2] - xy[0]
                chord = d1 if (d1 @ d1) >= (d2 @ d2) else d2
                clen = math.hypot(chord[0], chord[1])
                if clen > 1e-3:
                    nx_, ny_ = -chord[1] / clen, chord[0] / clen
                    proj = xy[:, 0] * nx_ + xy[:, 1] * ny_
                    p_lo, p_hi = float(proj.min()), float(proj.max())
                    pad_n = HALF * (abs(nx_) + abs(ny_))
                    p_cell = X * nx_ + Y * ny_
                    ok = (p_cell >= p_lo - pad_n + 0.05) & (p_cell <= p_hi + pad_n - 0.05)
                else:
                    ok = np.ones(len(X), bool)
                if ok.any():
                    ci, cj = c[0][ok], c[1][ok]
                    Is.append(ci)
                    Js.append(cj)
                    los.append(np.full(len(ci), qmin[2] - 8.0, np.float64))
                    his.append(np.full(len(ci), qmax[2], np.float64))
        if Is:
            self.put(
                np.concatenate(Is),
                np.concatenate(Js),
                np.concatenate(los),
                np.concatenate(his),
                0.0,
                "ground",
            )

    def _prop_pieces_loader(self):
        fs = self.fs
        if not hasattr(self, "_phy_cache"):
            self._phy_cache = {}
        cache = self._phy_cache

        def pieces(model):
            if fs is None or not model:
                return []
            if model not in cache:
                p = model.lower()[:-4] + ".phy"
                try:
                    cache[model] = phy_pieces(fs.read(p)) if p in fs else []
                except ASSET_ERRORS:
                    cache[model] = []
            return cache[model]

        return pieces

    def _load_static_props(self):
        if self.fs is None:
            return
        from .mdl import MDL

        fs = self.fs
        pieces = self._prop_pieces_loader()
        mdl_hull_cache = {}
        for p in self.bsp.static_props()[1]:
            if p["solid"] == 6:
                R, o = angle_matrix(*p["angles"]), np.array(p["origin"])
                for q in pieces(p["model"]):
                    self.sweep(("hull", q @ R.T + o, None), "prop:" + os.path.basename(p["model"])[:-4])
            elif p["solid"] == 2:
                mpath = p["model"]
                if mpath not in mdl_hull_cache:
                    try:
                        mdl_hull_cache[mpath] = MDL(fs, mpath).hull
                    except ASSET_ERRORS:
                        mdl_hull_cache[mpath] = None
                hull = mdl_hull_cache[mpath]
                if hull is not None:
                    self.sweep(
                        ("box", np.array(hull[0]) + p["origin"], np.array(hull[1]) + p["origin"]),
                        "prop:" + os.path.basename(mpath)[:-4],
                    )

    def _load_dynamic_props(self):
        if self.fs is None or self.sim is None:
            return
        pieces = self._prop_pieces_loader()
        for n in self.sim.nodes:
            if n.cls.startswith("prop_dynamic") and n.e.get("solid", "0") == "6" and self.sim.visible(n):
                R, o = angle_matrix(*[float(a) for a in n.e.get("angles", "0 0 0").split()]), np.array(n.e.origin)
                M = self.sim.matrix(n)
                for q in pieces(n.e.get("model", "")):
                    q = q @ R.T + o
                    if M is not None:
                        q = q @ M[:3, :3].T + M[:3, 3]
                    self.sweep(("hull", q, None), "prop:" + n.name)

    # -- free ranges ---------------------------------------------------------------------------------------------------------------
    def finish(self):
        if not self.col:
            self.F = np.zeros(0, np.float64)
            self.C = np.zeros(0, np.float64)
            self.NZ = np.zeros(0, np.float32)
            self.top_src = np.zeros(0, np.int32)
            self.c = np.zeros(0, np.int64)
            self.x = np.zeros(0, np.float64)
            self.y = np.zeros(0, np.float64)
            self.first = np.zeros(self.nx * self.ny + 1, np.int64)
            self.K = 0
            self.tab = np.full((self.nx * self.ny, 0), -1, np.int64)
            self.S = np.zeros(0, np.float64)
            return
        col, lo, hi = np.concatenate(self.col), np.concatenate(self.lo), np.concatenate(self.hi)
        nz, src = np.concatenate(self.nz), np.concatenate(self.src)
        BIG = 20000.0
        lower, upper = lo - CROUCH + col * BIG, hi + col * BIG
        o = np.argsort(lower, kind="stable")
        lower, upper, col, nz, src = lower[o], upper[o], col[o], nz[o], src[o]
        run = np.maximum.accumulate(upper)
        first = np.ones(len(lower), bool)
        first[1:] = lower[1:] > run[:-1] + 0.02
        # index of the solid that forms the top of the merged block
        new = np.ones(len(upper), bool)
        new[1:] = upper[1:] > run[:-1] + 1e-6
        arg = np.maximum.accumulate(np.where(new, np.arange(len(upper)), 0))
        start = np.nonzero(first)[0]
        end = np.r_[start[1:] - 1, len(lower) - 1]
        top, c, nzt, st = run[end], col[end], nz[arg[end]], src[arg[end]]
        same = np.r_[c[1:] == c[:-1], False]
        k = np.nonzero(same)[0]
        self.F = top[k] - c[k] * BIG
        self.C = lower[start[k + 1]] - c[k] * BIG
        self.NZ, self.top_src, self.c = nzt[k], st[k], c[k]
        n = len(k)
        self.x, self.y = self.x0 + (self.c // self.ny) * G, self.y0 + (self.c % self.ny) * G
        # table: column -> its nodes
        cnt = np.bincount(self.c, minlength=self.nx * self.ny)
        self.first = np.r_[0, np.cumsum(cnt)]
        slot = np.arange(n) - self.first[self.c]
        self.K = int(cnt.max())
        self.tab = np.full((self.nx * self.ny, self.K), -1, np.int64)
        self.tab[self.c, slot] = np.arange(n)
        # water surface over each node
        self.S = np.full(n, -1e9)
        for a, b, _ in self.water:
            m = (
                (self.x > a[0])
                & (self.x < b[0])
                & (self.y > a[1])
                & (self.y < b[1])
                & (self.F < b[2])
                & (self.F >= a[2] - 8)
            )
            self.S[m] = np.maximum(self.S[m], b[2])

    def links(self):
        """Directed edges (from, to, seconds, kind); kind 0 walk, 1 crouch, 2 jump, 3 fall, 4 swim."""
        if hasattr(self, "_links"):
            return self._links
        A, B, T, K = [], [], [], []
        idx = np.arange(len(self.F))
        grid_i, grid_j = self.c // self.ny, self.c % self.ny
        ok_a = self.NZ >= 0.69
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            i, j = grid_i + dx, grid_j + dy
            m = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
            a0 = idx[m]
            nb = self.tab[(i[m] * self.ny + j[m])]
            for s in range(self.K):
                b = nb[:, s]
                q = b >= 0
                a, b = a0[q], b[q]
                if not len(a):
                    continue
                Fa, Fb = self.F[a], self.F[b]
                z, top = np.maximum(Fa, Fb), np.minimum(self.C[a], self.C[b])
                rise = Fb - Fa
                wet = self.S[a] > Fa + 40
                lim = np.where(wet, np.maximum(self.S[a] + 30 - Fa, CJUMP), np.where(ok_a[a], CJUMP, 0.0))
                ok = (z <= top) & (rise <= lim)
                # a smooth slope is walked, a riser above step height is jumped
                a, b, rise, z, top, wet = a[ok], b[ok], rise[ok], z[ok], top[ok], wet[ok]
                kind = np.zeros(len(a), np.int8)
                kind[top - z < STAND - CROUCH] = 1
                kind[(rise > STEP)] = 2
                kind[rise < -STEP - 4] = 3
                kind[wet] = 4
                d = G * math.hypot(dx, dy)
                t = (
                    d / RUN
                    + np.where(kind == 1, d / RUN * 2, 0)
                    + np.where(kind == 2, 0.35, 0)
                    + np.where(kind == 3, np.sqrt(np.maximum(-rise, 0) / 400.0) * 0.6, 0)
                    + np.where(kind == 4, d / RUN * 0.4, 0)
                )
                A.append(a), B.append(b), T.append(t), K.append(kind)
        if not A:
            self._links = (
                np.zeros(0, np.int64),
                np.zeros(0, np.int64),
                np.zeros(0, np.float64),
                np.zeros(0, np.int8),
            )
        else:
            self._links = tuple(np.concatenate(q) for q in (A, B, T, K))
        return self._links

    def matrix(self, kinds=(0, 1, 2, 3, 4), rev=False):
        key = (tuple(kinds), bool(rev))
        cache = getattr(self, "_mat_cache", None)
        if cache is None:
            cache = self._mat_cache = {}
        if key in cache:
            return cache[key]
        a, b, t, k = self.links()
        m = np.isin(k, kinds)
        a, b, t = a[m], b[m], t[m]
        if rev:
            a, b = b, a
        n = len(self.F)
        mat = csr_matrix((t, (a, b)), shape=(n, n))
        cache[key] = mat
        return mat

    # -- queries --------------------------------------------------------------------------------------------------------------------
    def node(self, p, r=2, below=80, above=24):
        """Node on which something at p stands."""
        i, j = round((p[0] - self.x0) / G), round((p[1] - self.y0) / G)
        best, bi = 1e9, -1
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if not (0 <= i + di < self.nx and 0 <= j + dj < self.ny):
                    continue
                for n in self.tab[(i + di) * self.ny + j + dj]:
                    if n < 0:
                        continue
                    dz = p[2] - self.F[n]
                    if dz > below or dz < -above:
                        continue
                    d = math.hypot(self.x[n] - p[0], self.y[n] - p[1]) + abs(dz) * 0.5
                    if d < best:
                        best, bi = d, int(n)
        return bi

    def times(self, sources, kinds=(0, 1, 2, 3, 4), rev=False, limit=np.inf, pred=False, blocked=None):
        s = [n for n in (sources if isinstance(sources, (list, tuple, np.ndarray)) else [sources]) if n >= 0]
        if blocked is not None:
            s = [n for n in s if not blocked[n]]
        if not s or not len(self.F):
            inf = np.full(len(self.F), np.inf, dtype=np.float64)
            if pred:
                return inf, np.full(len(self.F), -9999, dtype=np.int32)
            return inf
        graph = self.matrix(kinds, rev)
        if blocked is not None and np.any(blocked):
            # One base graph serves both teams. Clear edges into forbidden
            # cells on a private CSR copy, also for the reverse query.
            graph = graph.copy()
            graph.data[blocked[graph.indices]] = 0
            graph.eliminate_zeros()
        return dijkstra(graph, indices=s, min_only=True, limit=limit, return_predecessors=pred)

    def clusters(self, mask, dz=20):
        """Group selected nodes that touch each other: [(count, centre, zmin, zmax, commonest support)] largest first."""
        idx = np.nonzero(mask)[0]
        if not len(idx):
            return []
        pos = np.full(len(self.F), -1, np.int64)
        pos[idx] = np.arange(len(idx))
        A, B = [], []
        grid_i, grid_j = self.c[idx] // self.ny, self.c[idx] % self.ny
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            i, j = grid_i + dx, grid_j + dy
            m = (i < self.nx) & (j < self.ny) & (j >= 0)
            nb = self.tab[(i[m] * self.ny + j[m])]
            for s in range(self.K):
                b = nb[:, s]
                q = b >= 0
                a, b = idx[m][q], b[q]
                ok = mask[b] & (np.abs(self.F[a] - self.F[b]) <= dz)
                A.append(pos[a[ok]]), B.append(pos[b[ok]])
        if not A:
            n, lab = len(idx), np.arange(len(idx), dtype=np.int32)
        else:
            a, b = np.concatenate(A), np.concatenate(B)
            n, lab = connected_components(
                csr_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(idx), len(idx))), directed=False
            )
        out = []
        for label in range(n):
            q = idx[lab == label]
            who = collections.Counter(self.names[s] for s in self.top_src[q]).most_common(1)[0][0]
            out.append(
                (
                    len(q),
                    (float(self.x[q].mean()), float(self.y[q].mean())),
                    float(self.F[q].min()),
                    float(self.F[q].max()),
                    who,
                    q,
                )
            )
        return sorted(out, key=lambda r: -r[0])
