"""Minimal MDL/VVD/VTX reader: bounds, $staticprop flag, skins, poses and LOD0 triangles."""

import struct

import numpy as np


def _cstr(d, o):
    e = d.index(b"\0", o)
    return d[o:e].decode("latin-1")


class MDL:
    def __init__(self, fs, path):
        self.path = path.lower().replace("\\", "/")
        self.fs = fs
        d = self.d = fs.read(self.path)
        if d[:4] != b"IDST":
            raise ValueError(f"Invalid MDL header for {path}")
        self.version, self.checksum = struct.unpack_from("<ii", d, 4)
        self.name = d[12:76].split(b"\0")[0].decode("latin-1")
        f = struct.unpack_from("<18f", d, 80)
        self.eyepos, self.illum = f[0:3], f[3:6]
        self.hull = (f[6:9], f[9:12])
        self.view = (f[12:15], f[15:18])
        (
            self.flags,
            self.nbones,
            self.boneidx,
            self.nbonectl,
            self.bonectlidx,
            self.nhitbox,
            self.hitboxidx,
            self.nlocalanim,
            self.localanimidx,
            self.nseq,
            self.seqidx,
            self.actver,
            self.evidx,
            self.ntex,
            self.texidx,
            self.ncd,
            self.cdidx,
            self.nskinref,
            self.nskinfam,
            self.skinidx,
            self.nbodyparts,
            self.bodypartidx,
        ) = struct.unpack_from("<22i", d, 152)
        self.staticprop = bool(self.flags & 0x10)

    @property
    def has_phys(self):
        return self.path[:-4] + ".phy" in self.fs

    def textures(self):
        out = []
        for i in range(self.ntex):
            b = self.texidx + i * 64
            out.append(_cstr(self.d, b + struct.unpack_from("<i", self.d, b)[0]))
        return out

    def cdmaterials(self):
        out = []
        for i in range(self.ncd):
            o = struct.unpack_from("<i", self.d, self.cdidx + 4 * i)[0]
            out.append(_cstr(self.d, o).replace("\\", "/"))
        return out

    def skin_table(self):
        n = self.nskinref * self.nskinfam
        t = struct.unpack_from(f"<{n}h", self.d, self.skinidx)
        return [t[i * self.nskinref : (i + 1) * self.nskinref] for i in range(self.nskinfam)]

    def material_paths(self, skin=0):
        """Resolve each texture slot to an existing materials/*.vmt for one skin family."""
        tex, cds = self.textures(), self.cdmaterials()
        tab = self.skin_table()
        row = tab[skin] if skin < len(tab) else tab[0]
        out = []
        for r in range(self.nskinref):
            name = tex[row[r]].replace("\\", "/")
            hit = None
            for cd in cds + [""]:
                p = ("materials/" + cd + name + ".vmt").lower().replace("//", "/")
                if p in self.fs:
                    hit = p
                    break
            out.append(hit)
        return out

    def mesh(self, body=0, posed=True):
        """-> (verts Nx3, normals Nx3, uv Nx2, [(skinref, tri index array)])"""
        base = self.path[:-4]
        vvd = self.fs.read(base + ".vvd")
        vtx = None
        for ext in (".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".vtx"):
            if base + ext in self.fs:
                vtx = self.fs.read(base + ext)
                break
        _id, _v, _c, _nlods = struct.unpack_from("<4i", vvd, 0)
        lodv = struct.unpack_from("<8i", vvd, 16)
        nfix, fixoff, vertoff, tanoff = struct.unpack_from("<4i", vvd, 48)
        vt = np.dtype([("w", "<f4", 3), ("b", "u1", 4), ("p", "<f4", 3), ("n", "<f4", 3), ("uv", "<f4", 2)])
        total = (tanoff - vertoff) // 48 if tanoff > vertoff else (len(vvd) - vertoff) // 48
        allv = np.frombuffer(vvd, vt, count=total, offset=vertoff)
        if nfix:
            parts = []
            for i in range(nfix):
                lod, src, n = struct.unpack_from("<3i", vvd, fixoff + 12 * i)
                if lod >= 0:
                    parts.append(allv[src : src + n])
            verts = np.concatenate(parts)
        else:
            verts = allv[: lodv[0]]
        groups = {}
        nbp, bpoff = struct.unpack_from("<ii", vtx, 28)
        for bi in range(nbp):
            mbase = struct.unpack_from("<4i", self.d, self.bodypartidx + bi * 16)
            mb = self.bodypartidx + bi * 16
            nmodels, mbaseval, midx = mbase[1], mbase[2], mbase[3]
            pick = (body // max(1, mbaseval)) % max(1, nmodels)
            vb = bpoff + bi * 8
            _nm_v, mo_v = struct.unpack_from("<ii", vtx, vb)
            m = mb + midx + pick * 148
            nmesh, meshidx, _nverts, vertidx = struct.unpack_from("<4i", self.d, m + 72)
            model_vstart = vertidx // 48
            vm = vb + mo_v + pick * 8
            nl, lo = struct.unpack_from("<ii", vtx, vm)
            if nl == 0:
                continue
            vl = vm + lo
            nme, meo = struct.unpack_from("<ii", vtx, vl)
            for mi in range(min(nme, nmesh)):
                me = m + meshidx + mi * 116
                mat, _mm, _mnv, mvo = struct.unpack_from("<4i", self.d, me)
                vme = vl + meo + mi * 9
                nsg, sgo = struct.unpack_from("<ii", vtx, vme)
                for si in range(nsg):
                    # TF2 (v48/49) strip group headers are 25 bytes; Alien-Swarm style are 33
                    sg = vme + sgo + si * 25
                    nv, vo, ni, io_, ns, so = struct.unpack_from("<6i", vtx, sg)
                    if nv <= 0 or ni <= 0:
                        continue
                    raw = np.frombuffer(
                        vtx,
                        np.dtype([("bw", "u1", 3), ("nb", "u1"), ("vid", "<u2"), ("bid", "u1", 3)]),
                        count=nv,
                        offset=sg + vo,
                    )
                    idx = np.frombuffer(vtx, "<u2", count=ni, offset=sg + io_)
                    vid = raw["vid"].astype(np.int64) + mvo + model_vstart
                    for st in range(ns):
                        sh = sg + so + st * 27
                        n_i, i_o, _n_v, _v_o, _nbo, fl = struct.unpack_from("<4ihB", vtx, sh)
                        seg = idx[i_o : i_o + n_i]
                        if fl & 1:
                            tri = seg[: len(seg) // 3 * 3].reshape(-1, 3)
                        else:
                            tri = np.array(
                                [
                                    (seg[k], seg[k + 1], seg[k + 2]) if k % 2 == 0 else (seg[k + 1], seg[k], seg[k + 2])
                                    for k in range(len(seg) - 2)
                                ],
                                dtype=np.int64,
                            ).reshape(-1, 3)
                        if len(tri):
                            groups.setdefault(mat, []).append(vid[tri])
        out = [(k, np.concatenate(v)) for k, v in groups.items()]
        P = verts["p"].astype(np.float32)
        N = verts["n"].astype(np.float32)
        if not self.staticprop and self.nseq and posed:
            T, w, b = self.pose(), verts["w"], np.minimum(verts["b"][:, :3], self.nbones - 1)
            w = w * (np.arange(3) < verts["b"][:, 3:])
            M = (T[b] * (w / np.maximum(w.sum(1, keepdims=True), 1e-6))[:, :, None, None]).sum(1)
            P = (np.einsum("nij,nj->ni", M[:, :, :3], P) + M[:, :, 3]).astype(np.float32)
            N = np.einsum("nij,nj->ni", M[:, :, :3], N).astype(np.float32)
        return P, N, verts["uv"].astype(np.float32), out

    def pose(self, seq=0, frame=0):
        """Skinning matrices (bones x 3 x 4) of one animation frame. The engine draws every animated model like this; the vertices
        on disk are in the bind pose, which often looks into another direction."""
        d, B = self.d, []
        for i in range(self.nbones):
            o = self.boneidx + 216 * i
            B.append(
                {
                    "parent": struct.unpack_from("<i", d, o + 4)[0],
                    "pos": np.array(struct.unpack_from("<3f", d, o + 32)),
                    "quat": np.array(struct.unpack_from("<4f", d, o + 44)),
                    "rot": np.array(struct.unpack_from("<3f", d, o + 60)),
                    "ps": struct.unpack_from("<3f", d, o + 72),
                    "rs": struct.unpack_from("<3f", d, o + 84),
                    "p2b": np.vstack([np.array(struct.unpack_from("<12f", d, o + 96)).reshape(3, 4), [0, 0, 0, 1]]),
                }
            )
        if self.nseq:
            sq = self.seqidx + 212 * seq
            a = self.localanimidx + 100 * struct.unpack_from("<h", d, sq + struct.unpack_from("<i", d, sq + 60)[0])[0]
            block, index = struct.unpack_from("<ii", d, a + 52)
            sec, secframes = struct.unpack_from("<ii", d, a + 80)
            if secframes:
                block, index = struct.unpack_from("<ii", d, a + sec + 8 * (frame // secframes))
                frame %= secframes
            o = a + index if block == 0 and index else 0

            def value(ptr, k):  # run-length coded short of one channel
                if not ptr[1]:
                    return 0
                q = ptr[0] + ptr[1]
                while True:
                    valid, total = d[q], d[q + 1]
                    if total == 0:
                        return 0
                    if total > k:
                        return struct.unpack_from("<h", d, q + 2 * (k + 1 if valid > k else valid))[0]
                    k -= total
                    q += 2 * (valid + 1)

            while o:
                bone, fl, nxt = struct.unpack_from("<BBh", d, o)
                if bone == 255:  # Empty animation channel list.
                    break
                if nxt < 0 or bone >= len(B):
                    raise ValueError(f"Invalid animation channel in {self.path}")
                b, q = B[bone], o + 4
                if fl & 0x02:
                    x, y, z = struct.unpack_from("<3H", d, q)
                    v = np.array([(x - 32768) / 32768.0, (y - 32768) / 32768.0, ((z & 0x7FFF) - 16384) / 16384.0])
                    b["quat"], q = np.append(v, np.sqrt(max(0.0, 1 - v @ v)) * (-1 if z & 0x8000 else 1)), q + 6
                elif fl & 0x20:
                    u = struct.unpack_from("<Q", d, q)[0]
                    v = np.array([((u >> (21 * i)) & 0x1FFFFF) - 1048576 for i in range(3)]) / 1048576.5
                    b["quat"], q = np.append(v, np.sqrt(max(0.0, 1 - v @ v)) * (-1 if u >> 63 else 1)), q + 8
                elif fl & 0x08:
                    off = struct.unpack_from("<3h", d, q)
                    r = np.array([value((q, off[i]), frame) * b["rs"][i] for i in range(3)]) + (
                        0 if fl & 0x10 else b["rot"]
                    )
                    c, t = np.cos(r / 2), np.sin(r / 2)
                    b["quat"] = np.array(
                        [
                            t[0] * c[1] * c[2] - c[0] * t[1] * t[2],
                            c[0] * t[1] * c[2] + t[0] * c[1] * t[2],
                            c[0] * c[1] * t[2] - t[0] * t[1] * c[2],
                            c[0] * c[1] * c[2] + t[0] * t[1] * t[2],
                        ]
                    )
                    q += 6
                if fl & 0x01:
                    b["pos"] = np.frombuffer(d, "<f2", 3, q).astype(float)
                elif fl & 0x04:
                    off = struct.unpack_from("<3h", d, q)
                    b["pos"] = np.array([value((q, off[i]), frame) * b["ps"][i] for i in range(3)]) + (
                        0 if fl & 0x10 else b["pos"]
                    )
                o = o + nxt if nxt else 0
        W, out = [], []
        for b in B:
            x, y, z, w = b["quat"]
            m = np.eye(4)
            m[:3, :3] = [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
            m[:3, 3] = b["pos"]
            W.append(W[b["parent"]] @ m if b["parent"] >= 0 else m)
            out.append((W[-1] @ b["p2b"])[:3])
        return np.array(out)

    def baked(self, vhv):
        """Vertex light that vrad baked for one placed prop (sp_hdr_N.vhv) -> linear colours in the order of mesh()'s vertices."""
        ver, _sum, fl, size, _n, nmesh = struct.unpack_from("<iIIIIi", vhv, 0)
        if ver != 2 or fl != 4 or size != 4:
            return None
        base = self.path[:-4]
        vtx = next(self.fs.read(base + e) for e in (".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".vtx") if base + e in self.fs)
        out = {}
        k = 0
        nbp, bpoff = struct.unpack_from("<ii", vtx, 28)
        for bi in range(nbp):
            _nm, nmodels, _mv, midx = struct.unpack_from("<4i", self.d, self.bodypartidx + bi * 16)
            vb = bpoff + bi * 8
            _nmv, mo_v = struct.unpack_from("<ii", vtx, vb)
            for mo in range(nmodels):
                m = self.bodypartidx + bi * 16 + midx + mo * 148
                nme, meshidx, _nv, vertidx = struct.unpack_from("<4i", self.d, m + 72)
                nl, lo = struct.unpack_from("<ii", vtx, vb + mo_v + mo * 8)
                for lod in range(nl):
                    vl = vb + mo_v + mo * 8 + lo + lod * 12
                    _nme, meo = struct.unpack_from("<ii", vtx, vl)
                    for mi in range(nme):
                        mvo = struct.unpack_from("<4i", self.d, m + meshidx + mi * 116)[3]
                        vme = vl + meo + mi * 9
                        nsg, sgo = struct.unpack_from("<ii", vtx, vme)
                        for si in range(nsg):
                            sg = vme + sgo + si * 25
                            nv, vo = struct.unpack_from("<2i", vtx, sg)
                            if k >= nmesh:
                                return None
                            l_, n_, off = struct.unpack_from("<3I", vhv, 40 + 28 * k)
                            k += 1
                            if l_ != lod or n_ != nv:
                                return None
                            if lod or mo:
                                continue
                            vid = (
                                np.frombuffer(
                                    vtx,
                                    np.dtype([("bw", "u1", 3), ("nb", "u1"), ("vid", "<u2"), ("bid", "u1", 3)]),
                                    count=nv,
                                    offset=sg + vo,
                                )["vid"].astype(np.int64)
                                + mvo
                                + vertidx // 48
                            )
                            out[(bi, mi, si)] = (
                                vid,
                                np.frombuffer(vhv, "u1", count=nv * 4, offset=off).reshape(-1, 4),
                            )
        if not out:
            return None
        C = np.zeros((max(v.max() for v, _ in out.values()) + 1, 3), np.float32)
        for v, c in out.values():
            C[v] = (c[:, 2::-1] / 255.0 * 2.0) ** 2.2  # bytes are BGRA; the shaders double them and undo the gamma
        return C
