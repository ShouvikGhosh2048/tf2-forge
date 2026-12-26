"""Offline BSP renderer (moderngl). Draws lightmapped world, displacements, brush entities, static/dynamic props,
overlays, ropes, water, 2D + 3D skybox and fog so the compiled map can be reviewed without launching the game."""

import math
import os
import re
import struct

import moderngl
import numpy as np
from PIL import Image

from .bsp import BSP
from .files import ASSET_ERRORS
from .mdl import MDL
from .sheets import look, persp
from .sim import Sim
from .vtf import VTF, load_vmt, tex_path

VS = """#version 330
uniform mat4 mvp; uniform mat4 world;
in vec3 p; in vec3 n; in vec2 uv; in vec2 luv; in float a; in vec3 vc;
out vec3 wp; out vec3 wn; out vec2 vuv; out vec2 vluv; out float va; out vec3 vcol;
void main(){ vec4 w=world*vec4(p,1); wp=w.xyz; wn=mat3(world)*n; gl_Position=mvp*w; vuv=uv; vluv=luv; va=a; vcol=vc; }"""

FS = """#version 330
uniform sampler2D t0; uniform sampler2D t1; uniform sampler2D lm; uniform samplerCube env;
uniform int mode;      // 0 opaque 1 alphatest 2 translucent 3 water 4 additive
uniform int lit;       // 0 lightmap 1 vertex/ambient cube 2 fullbright 3 baked vertex colour
uniform int two; uniform float expo; uniform vec3 eye; uniform vec4 fog; uniform vec2 fogr; uniform vec3 cube[6];
uniform vec3 sunDir; uniform vec3 sunCol; uniform vec4 tint; uniform float refl; uniform vec3 watercol; uniform float clipz;
uniform float time; uniform int white; uniform int cull;
in vec3 wp; in vec3 wn; in vec2 vuv; in vec2 vluv; in float va; in vec3 vcol; out vec4 o;
vec3 toLin(vec3 c){ return pow(c, vec3(2.2)); }
void main(){
  if(wp.z>clipz) discard;
  if(cull==1 && dot(wn,eye-wp)<0.0) discard;                                  // the engine never draws the back of a brush face
  vec4 c=texture(t0,vuv);
  if(two==1){ vec4 d=texture(t1,vuv); c=mix(c,d,clamp(va,0.0,1.0)); }
  if(mode==1 && c.a<0.5) discard;
  vec3 alb=toLin(c.rgb)*tint.rgb; if(white==1) alb=vec3(0.35); vec3 L; vec3 N=normalize(wn);
  if(lit==0) L=texture(lm,vluv).rgb;
  else if(lit==1){ vec3 s=N*N; L=s.x*(N.x>0?cube[0]:cube[1])+s.y*(N.y>0?cube[2]:cube[3])+s.z*(N.z>0?cube[4]:cube[5]);
     L+=sunCol*max(0.0,dot(N,-sunDir)); }
  else if(lit==3) L=vcol;
  else L=vec3(1.0);
  vec3 col=alb*L*expo; float al=c.a*tint.a;
  vec3 V=normalize(wp-eye);
  if(mode==3){ vec2 q=wp.xy/64.0; vec3 bn=normalize(vec3(sin(q.x*1.7+q.y*0.8)*0.05+sin(q.y*3.1-q.x*1.3)*0.035, cos(q.y*1.9-q.x*0.6)*0.05+sin(q.x*2.7)*0.03, 1.0));
     vec3 R=reflect(V,bn); R.z=abs(R.z); float f=0.12+0.88*pow(1.0-max(0.0,-V.z),4.0);
     col=mix(watercol*expo, toLin(texture(env,vec3(-R.y,R.z,-R.x)).rgb), clamp(f,0.0,0.85)); al=0.86; }
  else if(refl>0.0){ vec3 R=reflect(V,N); col+=toLin(texture(env,vec3(-R.y,R.z,-R.x)).rgb)*refl; }
  float d=distance(wp,eye); float fg=clamp((d-fogr.x)/max(1.0,fogr.y-fogr.x),0.0,1.0)*fog.a;
  if(mode==4) col*= (1.0-fg); else col=mix(col,toLin(fog.rgb),fg);
  col=pow(clamp(col,0.0,1.0),vec3(1.0/2.2));
  if(mode==4) col*=al;
  o=vec4(col, (mode==2||mode==3||mode==4)?al:1.0);
}"""

SKY_VS = """#version 330
in vec2 p; out vec2 q; void main(){ q=p; gl_Position=vec4(p,0.9999,1); }"""
SKY_FS = """#version 330
uniform mat3 inv; uniform vec2 tanf; uniform samplerCube env; in vec2 q; out vec4 o;
void main(){ vec3 d=normalize(inv*vec3(q*tanf,-1.0)); o=vec4(texture(env,vec3(-d.y,d.z,-d.x)).rgb,1); }"""

SKIP_CLASSES = {
    "func_nav_blocker",
    "func_areaportal",
    "func_areaportalwindow",
    "func_occluder",
    "func_nobuild",
    "func_respawnroom",
    "func_regenerate",
    "func_tracktrain",
    "func_dustmotes",
    "func_smokevolume",
    "func_precipitation",
    "func_nogrenades",
    "func_clip_vphysics",
}


def angle_matrix(pitch, yaw, roll):
    p, y, r = (math.radians(a) for a in (pitch, yaw, roll))
    sp, cp, sy, cy, sr, cr = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    return np.array(
        [
            [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
            [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
            [-sp, sr * cp, cr * cp],
        ]
    )


class PakFS:
    """Game VPKs plus the files embedded in one BSP."""

    def __init__(self, fs, bsp):
        self.fs = fs
        self.z = bsp.pak()
        self.names = {n.lower().replace("\\", "/"): n for n in self.z.namelist()} if self.z else {}

    def __contains__(self, k):
        k = k.lower().replace("\\", "/")
        return k in self.names or k in self.fs

    def read(self, k):
        k = k.lower().replace("\\", "/")
        if k in self.names:
            return self.z.read(self.names[k])
        return self.fs.read(k)


class Scene:
    def __init__(self, path, size=(1280, 720), fs=None, exposure=1.0, maxtex=512, ents_visible=None):
        self.bsp = b = BSP(path)
        self.fs = PakFS(fs, b)
        self.load_errors = []
        self.size = size
        self.expo = exposure
        self.maxtex = maxtex
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.sky = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.msaa = self.ctx.framebuffer(
            [self.ctx.renderbuffer(size, 4, samples=4)], self.ctx.depth_renderbuffer(size, samples=4)
        )
        self.fbo = self.ctx.simple_framebuffer(size, 4)
        self.texcache, self.matcache, self.modelcache, self.meshes, self.partvb = {}, {}, {}, {}, {}
        self.ents = b.entities()
        self.hide = set()
        self.sim = Sim(b)
        self._load_env()
        self._load_faces()
        self._load_props()
        self._load_overlays()
        self._load_ropes()

    # -- environment --------------------------------------------------------
    def _load_env(self):
        ws = self.ents[0]
        self.skyname = ws.get("skyname", "sky_day01_01")
        faces = {}
        for s in ("rt", "lf", "bk", "ft", "up", "dn"):
            im = None
            for cand in (self.skyname + s,):
                v = load_vmt(self.fs, "skybox/" + cand)
                if v:
                    for key in ("$basetexture", "$hdrbasetexture", "$hdrcompressedtexture"):
                        bt = v[1].get(key)
                        if bt and tex_path(bt) in self.fs:
                            im = VTF(self.fs.read(tex_path(bt))).image(512)
                            break
            if im is None:
                im = np.full((64, 64, 4), 120, np.uint8)
            if im.dtype != np.uint8:
                im = np.clip(np.clip(im, 0, None) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
            pi = Image.fromarray(im[..., :3])
            if pi.size[0] != pi.size[1]:
                full = Image.new("RGB", (pi.size[0], pi.size[0]), tuple(int(x) for x in np.asarray(pi)[-1].mean(0)))
                full.paste(pi, (0, 0))
                pi = full
            faces[s] = pi.resize((512, 512), Image.BILINEAR)
        # Cube axes used in the shader: (-y, z, -x). GL +X = source -y (rt), -X = +y (lf), +Y = up, -Y = dn, +Z = -x (bk), -Z = +x (ft)
        order = [faces["rt"], faces["lf"], faces["up"], faces["dn"], faces["bk"], faces["ft"]]
        # sky side images are authored viewed from inside
        order[2] = order[2].rotate(0)
        self.env = self.ctx.texture_cube((512, 512), 3, b"".join(i.tobytes() for i in order))
        self.env.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fog = ((0.6, 0.65, 0.7, 0.0), (0.0, 10000.0))
        self.skyfog = self.fog
        self.skycam = None
        self.sun = (np.array([0, 0, -1.0]), np.zeros(3))
        for e in self.ents:
            if e.cls == "env_fog_controller" and e.get("fogenable", "0") == "1":
                self.fog = self._fogof(e)
            elif e.cls == "sky_camera":
                self.skycam = (np.array(e.origin), float(e.get("scale", 16)))
                self.skyfog = self._fogof(e) if e.get("fogenable", "0") == "1" else ((0, 0, 0, 0), (0, 1))
            elif e.cls == "light_environment":
                col = [float(x) for x in e.get("_lighthdr", "-1 -1 -1 1").split()]
                if col[0] < 0:
                    col = [float(x) for x in e["_light"].split()]
                pitch = float(e.get("pitch", "0"))
                yaw = float(e.get("angles", "0 0 0").split()[1])
                p, y = math.radians(pitch), math.radians(yaw)
                d = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)])
                self.sun = (d, (np.array(col[:3]) / 255.0) ** 2.2 * col[3] / 255.0)

    @staticmethod
    def _fogof(e):
        c = [float(x) / 255 for x in e.get("fogcolor", "128 128 128").split()[:3]]
        r = ((*c, float(e.get("fogmaxdensity", 1))), (float(e.get("fogstart", 0)), float(e.get("fogend", 1e5))))
        if e.get("fogblend", "0") == "1":
            d = (
                -angle_matrix(*[float(x) for x in e.get("angles", "0 0 0").split()])[:, 0]
                if e.get("use_angles", "0") == "1"
                else np.array([float(x) for x in e.get("fogdir", "1 0 0").split()])
            )
            r += (np.array([float(x) / 255 for x in e.get("fogcolor2", "128 128 128").split()[:3]]), d)
        return r

    def _fogset(self, fog, fwd):
        """Two-colour fog: the engine blends by view direction, once per frame."""
        c = np.array(fog[0][:3])
        if len(fog) > 2:
            f = 0.5 * float(np.dot(fwd, fog[3])) + 0.5
            c = c * f + fog[2] * (1 - f)
        self.prog["fog"].value = (*[float(x) for x in c], fog[0][3])
        self.prog["fogr"].value = fog[1]

    # -- materials -----------------------------------------------------------
    def tex(self, name):
        if name not in self.texcache:
            try:
                v = VTF(self.fs.read(tex_path(name)))
                im = v.image(self.maxtex)
                if im.dtype != np.uint8:
                    im = np.dstack(
                        [np.clip(np.clip(im, 0, None) ** (1 / 2.2) * 255, 0, 255), np.full(im.shape[:2], 255)]
                    ).astype(np.uint8)
                size = (v.w, v.h)
            except ASSET_ERRORS as exc:
                self.load_errors.append((name, str(exc)[:120]))
                im = np.full((8, 8, 4), (255, 0, 255, 255), np.uint8)
                size = (64, 64)
            t = self.ctx.texture((im.shape[1], im.shape[0]), 4, im.copy().tobytes())
            t.build_mipmaps()
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.anisotropy = 8.0
            self.texcache[name] = (t, size)
        return self.texcache[name]

    def material(self, name):
        name = name.lower().replace("\\", "/")
        if name in self.matcache:
            return self.matcache[name]
        m = {
            "mode": 0,
            "t0": None,
            "t1": None,
            "tint": (1, 1, 1, 1),
            "refl": 0.0,
            "water": (0.1, 0.25, 0.25),
            "full": False,
            "skip": False,
            "nocull": False,
        }
        if "/tools/" in "/" + name or name.startswith("tools"):
            m["skip"] = True
        v = load_vmt(self.fs, name)
        if v is None:
            m["t0"] = "__missing__"
            self.matcache[name] = m
            return m
        sh, p = v

        def g(key, default="0"):
            value = p.get(key, default)
            return default if isinstance(value, dict) else str(value)

        m["t0"] = g("$basetexture", "") or None
        if sh in ("water", "refract", "eyes") or (sh == "water_dx9"):
            m["mode"] = 3 if sh != "refract" else 2
            fc = re.findall(r"[\d.]+", g("$fogcolor", "{20 60 60}"))
            if len(fc) >= 3:
                f = np.array([float(x) for x in fc[:3]])
                m["water"] = tuple(f / 255.0 if f.max() > 1 else f)
            m["t0"] = m["t0"] or "__white__"
        elif g("$alphatest") == "1":
            m["mode"] = 1
        elif g("$translucent") == "1" or g("$vertexalpha") == "1":
            m["mode"] = 2
        if g("$additive") == "1":
            m["mode"] = 4
        if sh in (
            "unlitgeneric",
            "sprite",
            "spritecard",
            "unlittwotexture",
            "monitorscreen",
            "modulate",
            "decalmodulate",
        ):
            m["full"] = True
        if sh in ("modulate", "decalmodulate"):
            m["skip"] = True
        if g("$selfillum") == "1":
            m["self"] = True
        if g("$nocull") == "1":
            m["nocull"] = True
        if sh in ("worldvertextransition", "lightmapped_4wayblend", "multiblend") and p.get("$basetexture2"):
            m["t1"] = p["$basetexture2"]
        if "$envmap" in p and sh.startswith("lightmappedgeneric"):
            tn = [float(x) for x in re.findall(r"[\d.]+", g("$envmaptint", "1 1 1"))] or [1.0]
            m["refl"] = min(0.25, 0.35 * sum(tn) / len(tn))
        c = [float(x) for x in re.findall(r"[\d.]+", g("$color2", g("$color", "")))]
        if len(c) >= 3:
            c = c[:3]
            if max(c) > 4:
                c = [x / 255 for x in c]
            m["tint"] = (*[x**2.2 for x in c], 1.0)
        if "$alpha" in p:
            try:
                m["tint"] = (*m["tint"][:3], float(p["$alpha"]))
                if m["mode"] == 0 and float(p["$alpha"]) < 1:
                    m["mode"] = 2
            except (TypeError, ValueError):
                pass
        self.matcache[name] = m
        return m

    def bind(self, m):
        def get(n):
            if n == "__white__":
                if n not in self.texcache:
                    self.texcache[n] = (self.ctx.texture((1, 1), 4, b"\xff" * 4), (1, 1))
                return self.texcache[n][0]
            return self.tex(n or "__missing__")[0]

        get(m["t0"]).use(0)
        if m["t1"]:
            self.tex(m["t1"])[0].use(1)
        self.prog["two"].value = 1 if m["t1"] else 0
        self.prog["mode"].value = m["mode"]
        self.prog["tint"].value = m["tint"]
        self.prog["refl"].value = m["refl"]
        self.prog["watercol"].value = m["water"]

    # -- world geometry --------------------------------------------------------
    def _load_faces(self):
        b = self.bsp
        hdr = len(b.lump("LIGHTING_HDR")) > 0 and len(b.lump("FACES_HDR")) > 0
        self.hdr = hdr
        faces = b.faces(hdr)
        light = np.frombuffer(b.lump("LIGHTING_HDR" if hdr else "LIGHTING"), np.uint8)
        light = light[: len(light) // 4 * 4].reshape(-1, 4)
        V, E, S = b.vertexes(), b.edges(), b.surfedges()
        ti, td, names = b.texinfo(), b.texdata(), b.texnames()
        planes = b.planes()
        disp, dv = b.dispinfo(), b.dispverts()
        models = b.models()
        AT = 4096
        atlas = np.zeros((AT, AT, 3), np.float32)
        atlas[:2, :2] = 1.0
        shelf = [2, 0, 0]  # x, y, h
        # sky area
        self.sky_faces = set()
        if self.skycam is not None:
            area = self._area_of(self.skycam[0])
            lf = b.arr("LEAFFACES", "<u2")
            for leaf in b.leafs():
                if (int(leaf["areaflags"]) & 0x1FF) == area and leaf["cluster"] >= 0:
                    first = leaf["firstleafface"]
                    self.sky_faces.update(lf[first : first + leaf["numleaffaces"]].tolist())
        self.batches = []  # (kind, modelidx, matname, arrays)
        acc = {}
        owner = np.zeros(len(faces), np.int32)
        for mi, m in enumerate(models):
            owner[m["firstface"] : m["firstface"] + m["numfaces"]] = mi
        self.tri_count = 0
        for fi in range(len(faces)):
            f = faces[fi]
            if f["texinfo"] < 0:
                continue
            t = ti[f["texinfo"]]
            if t["flags"] & (0x2 | 0x4 | 0x80 | 0x40 | 0x100 | 0x200):  # sky2d sky nodraw trigger hint skip
                continue
            tdat = td[t["texdata"]]
            name = names[tdat["name"]].lower()
            mat = self.material(name)
            if mat["skip"]:
                continue
            P = b.face_verts(f, V, E, S).astype(np.float64)
            n = planes[f["planenum"]]["n"]  # both directions of a plane are stored, no sign to apply
            w, h = int(f["lmsize"][0]) + 1, int(f["lmsize"][1]) + 1
            has = f["lightofs"] >= 0 and w * h > 0 and f["styles"][0] != 255 and not (t["flags"] & 0x400)
            ox = oy = 0
            if has:
                o = f["lightofs"] // 4
                c = light[o : o + w * h]
                if len(c) == w * h:
                    lin = (
                        c[:, :3].astype(np.float32)
                        * np.exp2(c[:, 3].astype(np.int8).astype(np.float32))[:, None]
                        / 255.0
                    )
                    if shelf[0] + w + 1 > AT:
                        shelf = [0, shelf[1] + shelf[2] + 1, 0]
                    if shelf[1] + h + 1 < AT:
                        ox, oy = shelf[0], shelf[1]
                        atlas[oy : oy + h, ox : ox + w] = lin.reshape(h, w, 3)
                        shelf[0] += w + 1
                        shelf[2] = max(shelf[2], h)
                    else:
                        has = False
                else:
                    has = False
            tw, th = max(1, tdat["w"]), max(1, tdat["h"])
            if f["dispinfo"] >= 0:
                d = disp[f["dispinfo"]]
                sp = np.array(d["start"])
                k = int(np.argmin(((P - sp) ** 2).sum(1)))
                P = np.roll(P, -k, 0)
                sz = (1 << d["power"]) + 1
                u = np.linspace(0, 1, sz)
                vv = dv[d["vert_start"] : d["vert_start"] + sz * sz]
                A = P[0][None] + (P[1] - P[0])[None] * u[:, None]
                B = P[3][None] + (P[2] - P[3])[None] * u[:, None]
                flat = A[:, None] + (B - A)[:, None] * u[None, :, None]
                pos = flat.reshape(-1, 3) + vv["vec"] * vv["dist"][:, None]
                uv = np.stack(
                    [
                        (flat.reshape(-1, 3) @ t["tv"][0, :3] + t["tv"][0, 3]) / tw,
                        (flat.reshape(-1, 3) @ t["tv"][1, :3] + t["tv"][1, 3]) / th,
                    ],
                    1,
                )
                gu, gv = np.meshgrid(u, u, indexing="ij")
                luv = np.stack([ox + 0.5 + gv.ravel() * (w - 1), oy + 0.5 + gu.ravel() * (h - 1)], 1) / AT
                al = vv["alpha"] / 255.0
                g = pos.reshape(sz, sz, 3)
                du = np.gradient(g, axis=0)
                dw = np.gradient(g, axis=1)
                nn = np.cross(dw, du).reshape(-1, 3)
                nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
                if nn.mean(0) @ n < 0:
                    nn = -nn
                idx = []
                for i in range(sz - 1):
                    for j in range(sz - 1):
                        a0 = i * sz + j
                        if (i + j) % 2 == 0:
                            idx += [a0, a0 + sz, a0 + sz + 1, a0, a0 + sz + 1, a0 + 1]
                        else:
                            idx += [a0, a0 + sz, a0 + 1, a0 + 1, a0 + sz, a0 + sz + 1]
                idx = np.array(idx)
            else:
                pos = P
                uv = np.stack([(P @ t["tv"][0, :3] + t["tv"][0, 3]) / tw, (P @ t["tv"][1, :3] + t["tv"][1, 3]) / th], 1)
                lu = P @ t["lv"][0, :3] + t["lv"][0, 3] - f["lmmins"][0] + 0.5 + ox
                lv = P @ t["lv"][1, :3] + t["lv"][1, 3] - f["lmmins"][1] + 0.5 + oy
                luv = np.stack([lu, lv], 1) / AT
                nn = np.repeat(n[None], len(P), 0)
                al = np.zeros(len(P))
                k = np.arange(1, len(P) - 1)
                idx = np.stack([np.zeros_like(k), k, k + 1], 1).ravel()
            if not has:
                luv = np.full((len(pos), 2), 1.0 / AT)
            data = np.hstack([pos, nn, uv, luv, al.reshape(-1, 1), np.ones((len(pos), 3))]).astype(np.float32)
            sky = fi in self.sky_faces
            if (
                f["dispinfo"] >= 0 and self.skycam is not None
            ):  # vbsp leaves displacements out of the leaves' face lists
                sky = self._area_of(P.mean(0) + n * 2) == self._area_of(self.skycam[0])
            key = ("sky" if (sky and owner[fi] == 0) else "world", int(owner[fi]), name)
            acc.setdefault(key, []).append(data[idx])
            self.tri_count += len(idx) // 3
        self.lm = self.ctx.texture((AT, AT), 3, atlas.astype("f2").tobytes(), dtype="f2")
        self.lm.filter = (moderngl.LINEAR, moderngl.LINEAR)
        for (kind, mi, name), arrs in acc.items():
            a = np.concatenate(arrs)
            self.batches.append((kind, mi, name, self._vao(a), len(a)))
        self.model_ent = {}
        for i, e in enumerate(self.ents):
            m = e.get("model", "")
            if m.startswith("*"):
                self.model_ent[int(m[1:])] = i

    def _vao(self, a):
        vb = self.ctx.buffer(a.astype("f4").tobytes())
        return self.ctx.vertex_array(self.prog, [(vb, "3f 3f 2f 2f 1f 3f", "p", "n", "uv", "luv", "a", "vc")])

    # -- tree queries -------------------------------------------------------------
    def leaf_at(self, p):
        if not hasattr(self, "_tree"):
            nd, pl = self.bsp.nodes(), self.bsp.planes()
            self._tree = (
                nd["planenum"].tolist(),
                nd["children"].tolist(),
                pl["n"].astype(float),
                pl["d"].astype(float),
            )
        pn, ch, N, D = self._tree
        i = 0
        while i >= 0:
            k = pn[i]
            i = ch[i][0] if N[k] @ p - D[k] >= 0 else ch[i][1]
        return -1 - i

    def _area_of(self, p):
        return int(self.bsp.leafs()[self.leaf_at(np.asarray(p, float))]["areaflags"]) & 0x1FF

    def solid(self, p):
        return bool(self.bsp.leafs()[self.leaf_at(np.asarray(p, float))]["contents"] & 1)

    def sun_visible(self, p):
        d = -self.sun[0]
        L = self.bsp.leafs()["contents"]
        for t in list(range(24, 400, 24)) + list(range(400, 3000, 64)):
            q = p + d * t
            if L[self.leaf_at(q)] & 1:
                fl = self._skyleaf(q)
                return fl
        return True

    def _skyleaf(self, q):
        # a solid hit counts as sky when the last open leaf before it has the sky flag
        back = q + self.sun[0] * 70
        lf = self.bsp.leafs()[self.leaf_at(back)]
        return bool((int(lf["areaflags"]) >> 9) & 0x5)

    def ambient_cube(self, p):
        b = self.bsp
        if not hasattr(self, "_amb"):
            sfx = "_HDR" if self.hdr and len(b.lump("LEAF_AMBIENT_LIGHTING_HDR")) else ""
            self._amb = (
                b.arr("LEAF_AMBIENT_INDEX" + sfx, [("n", "<u2"), ("f", "<u2")]),
                b.arr(
                    "LEAF_AMBIENT_LIGHTING" + sfx,
                    [("c", "u1", (6, 4)), ("x", "u1"), ("y", "u1"), ("z", "u1"), ("pad", "u1")],
                ),
            )
        idx, samp = self._amb
        li = self.leaf_at(np.asarray(p, float))
        if li < len(idx) and idx[li]["n"] > 0:
            lf = b.leafs()[li]
            s = samp[idx[li]["f"] : idx[li]["f"] + idx[li]["n"]]
            fr = (np.asarray(p) - lf["mins"]) / np.maximum(1, lf["maxs"].astype(float) - lf["mins"]) * 255
            dd = (s["x"] - fr[0]) ** 2 + (s["y"] - fr[1]) ** 2 + (s["z"] - fr[2]) ** 2
            c = s["c"][int(np.argmin(dd))]
            return (
                c[:, :3].astype(float) * np.exp2(c[:, 3].astype(np.int8).astype(float))[:, None]
            )  # already 0..1, unlike lightmaps
        return np.full((6, 3), 0.15)

    # -- props ------------------------------------------------------------------------
    def model(self, path, skin, body=0):
        key = (path.lower(), skin, body)
        if key not in self.modelcache:
            try:
                m = MDL(self.fs, path)
                P, N, UV, groups = m.mesh(body)
                mats = m.material_paths(skin)
                parts = []
                self.meshes[key] = []
                for ref, tri in groups:
                    i = tri.ravel()
                    a = np.hstack(
                        [P[i], N[i], UV[i], np.zeros((len(i), 2)), np.zeros((len(i), 1)), np.ones((len(i), 3))]
                    )
                    mt = mats[ref] if ref < len(mats) else None
                    parts.append((mt[10:-4] if mt else "__missing__", self._vao(a), len(i)))
                    self.meshes[key].append((i, a[:, :8].astype("f4")))
                self.modelcache[key] = parts
            except (*ASSET_ERRORS, moderngl.Error) as ex:
                self.load_errors.append((path, str(ex)[:120]))
                self.modelcache[key] = []
        return self.modelcache[key]

    def baked(self, i, path, skin):
        """The model's parts with the vertex light that vrad stored for static prop i, or None when there is none."""
        n = f"sp_hdr_{i}.vhv"
        if n not in self.fs.names:
            return None
        C = MDL(self.fs, path).baked(self.fs.read(n))
        parts = self.model(path, skin)
        if C is None or not parts:
            return None
        out = []
        for (name, _vao, cnt), (idx, a) in zip(parts, self.meshes[(path.lower(), skin, 0)]):
            c = np.zeros((len(idx), 3), "f4")
            ok = idx < len(C)
            c[ok] = C[idx[ok]]
            if (path.lower(), skin, name) not in self.partvb:
                self.partvb[(path.lower(), skin, name)] = self.ctx.buffer(a.tobytes())
            vb = self.partvb[(path.lower(), skin, name)]
            out.append(
                (
                    name,
                    self.ctx.vertex_array(
                        self.prog, [(vb, "3f 3f 2f", "p", "n", "uv"), (self.ctx.buffer(c.tobytes()), "3f", "vc")]
                    ),
                    cnt,
                )
            )
        return out

    def _light_for(self, p):
        cube = self.ambient_cube(p)
        sun = self.sun[1] if self.sun_visible(np.asarray(p, float)) else np.zeros(3)
        return cube.astype(np.float32), sun.astype(np.float32)

    def _light_box(self, o, R, hull):
        """Average light around a prop's bounding box (stands in for baked per-vertex lighting in quick previews)."""
        lo, hi = np.array(hull[0], float), np.array(hull[1], float)
        c, e = (lo + hi) / 2, (hi - lo) / 2 + 10
        if e.max() < 40:
            return None
        cubes, suns = [], []
        for d in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
            q = o + R @ (c + e * np.array(d))
            if self.solid(q):
                continue
            a, b = self._light_for(q)
            cubes.append(a)
            suns.append(b)
        if not cubes:
            return None
        return np.mean(cubes, 0).astype(np.float32), np.mean(suns, 0).astype(np.float32)

    def _load_props(self):
        self.props = []
        _, sp = self.bsp.static_props()
        skyc = self.skycam
        for i, p in enumerate(sp):
            o = np.array(p["origin"])
            lo = np.array(p["light"]) if (p["flags"] & 0x2) else None
            try:
                m = MDL(self.fs, p["model"])
            except ASSET_ERRORS as ex:
                self.load_errors.append((p["model"], str(ex)[:120]))
                continue
            R = angle_matrix(*p["angles"])
            ctr = o + R @ np.array([(m.hull[0][k] + m.hull[1][k]) / 2 for k in range(3)])
            q = lo if lo is not None else ctr
            if self.solid(q):
                q = o + np.array([0, 0, 24.0])
            insky = skyc is not None and self._area_of(q) == self._area_of(skyc[0])
            li = self._light_for(q)
            if lo is None:
                li = self._light_box(o, R, m.hull) or li
            self.props.append(
                {
                    "model": p["model"],
                    "skin": p["skin"],
                    "o": o,
                    "R": R,
                    "light": li,
                    "sky": insky,
                    "body": 0,
                    "name": "",
                    "cls": "prop_static",
                    "baked": self.baked(i, p["model"], p["skin"]),
                }
            )
        for ei, e in enumerate(self.ents):
            if (
                e.cls.startswith("prop_dynamic")
                or e.cls.startswith("prop_physics")
                or e.cls
                in (
                    "item_healthkit_small",
                    "item_healthkit_medium",
                    "item_healthkit_full",
                    "item_ammopack_small",
                    "item_ammopack_medium",
                    "item_ammopack_full",
                    "team_control_point",
                )
            ):
                mdl = e.get("model", "")
                if e.cls.startswith("item_"):
                    s = e.cls.split("_")
                    mdl = "models/items/{}_{}.mdl".format(
                        {"healthkit": "medkit", "ammopack": "ammopack"}[s[1]],
                        {"full": "large"}.get(s[2], s[2]),
                    )
                if e.cls == "team_control_point":
                    mdl = ""
                if not mdl.endswith(".mdl"):
                    continue
                o = np.array(e.origin)
                q = o + np.array([0, 0, 24.0])
                R = angle_matrix(*[float(x) for x in e.get("angles", "0 0 0").split()])
                insky = skyc is not None and self._area_of(q) == self._area_of(skyc[0])
                self.props.append(
                    {
                        "model": mdl,
                        "skin": int(float(e.get("skin", 0))),
                        "o": o,
                        "R": R,
                        "light": self._light_for(q),
                        "sky": insky,
                        "body": int(e.get("body", e.get("setbodygroup", 0)) or 0),
                        "name": e.get("targetname", ""),
                        "cls": e.cls,
                        "scale": float(e.get("modelscale", 1) or 1),
                        "ent": ei,
                    }
                )

    def _load_overlays(self):
        self.overlays = []
        d = self.bsp.lump("OVERLAYS")
        ti, td, names = self.bsp.texinfo(), self.bsp.texdata(), self.bsp.texnames()
        for i in range(len(d) // 352):
            b = i * 352
            _id, tex, _fc = struct.unpack_from("<ihH", d, b)
            u0, u1, v0, v1 = struct.unpack_from("<4f", d, b + 264)
            uvp = np.array(struct.unpack_from("<12f", d, b + 280)).reshape(4, 3)
            org = np.array(struct.unpack_from("<3f", d, b + 328))
            nrm = np.array(struct.unpack_from("<3f", d, b + 340))
            bu = np.array([uvp[0, 2], uvp[1, 2], uvp[2, 2]])
            bv = np.cross(nrm, bu)
            if uvp[3, 2] == 1:
                bv = -bv
            pts = np.array([org + bu * q[0] + bv * q[1] + nrm * 0.6 for q in uvp])
            uv = np.array([[u0, v0], [u0, v1], [u1, v1], [u1, v0]])
            name = names[td[ti[tex]["texdata"]]["name"]].lower()
            idx = [0, 1, 2, 0, 2, 3]
            a = np.hstack(
                [pts[idx], np.repeat(nrm[None], 6, 0), uv[idx], np.zeros((6, 2)), np.zeros((6, 1)), np.ones((6, 3))]
            )
            q = org + nrm * 8
            insky = self.skycam is not None and self._area_of(q) == self._area_of(self.skycam[0])
            self.overlays.append((name, self._vao(a), 6, self._light_for(q), insky))

    def _load_ropes(self):
        self.ropes = []
        by = {}
        for e in self.ents:
            if e.cls in ("move_rope", "keyframe_rope") and e.get("targetname"):
                by[e["targetname"].lower()] = e
        for e in self.ents:
            if e.cls in ("move_rope", "keyframe_rope") and e.get("nextkey", "").lower() in by:
                a, c = np.array(e.origin), np.array(by[e["nextkey"].lower()].origin)
                slack = float(e.get("slack", 25)) - 100  # the engine's rope is distance + slack - 100 units long
                L = np.linalg.norm(c - a)
                sag = math.sqrt(3.0 / 8.0 * L * slack) if slack > 0 else 0
                w = float(e.get("width", 2)) / 2
                n = 10
                pts = [a + (c - a) * t + np.array([0, 0, -4 * sag * t * (1 - t)]) for t in np.linspace(0, 1, n + 1)]
                tri = []
                for i in range(n):
                    d = pts[i + 1] - pts[i]
                    s = np.cross(d, [0, 0, 1.0])
                    if np.linalg.norm(s) < 1e-3:
                        s = np.array([1.0, 0, 0])
                    s = s / np.linalg.norm(s) * w
                    u = np.array([0, 0, w])
                    for k in (s, u):
                        q = [pts[i] - k, pts[i] + k, pts[i + 1] + k, pts[i + 1] - k]
                        tri += [q[0], q[1], q[2], q[0], q[2], q[3]]
                tri = np.array(tri)
                m = len(tri)
                arr = np.hstack(
                    [
                        tri,
                        np.tile([0, 0, 1.0], (m, 1)),
                        np.zeros((m, 2)),
                        np.zeros((m, 2)),
                        np.zeros((m, 1)),
                        np.ones((m, 3)),
                    ]
                )
                insky = self.skycam is not None and self._area_of(a) == self._area_of(self.skycam[0])
                self.ropes.append((e.get("ropematerial", "cable/cable"), self._vao(arr), m, insky))

    # -- drawing ------------------------------------------------------------------------
    def _draw_pass(self, sky, mvp, eye, translucent, base):
        pr = self.prog
        pr["mvp"].write(mvp.T.astype("f4").tobytes())
        pr["eye"].value = tuple(float(x) for x in eye)
        self._fogset(self.skyfog if sky else self.fog, self.fwd)
        for kind, mi, name, vao, n in self.batches:
            if (kind == "sky") != sky:
                continue
            m = self.material(name)
            if (m["mode"] in (2, 3, 4)) != translucent:
                continue
            W = base
            if mi:
                ei = self.model_ent.get(mi)
                if ei is None:
                    continue
                e = self.ents[ei]
                if e.cls in SKIP_CLASSES or e.cls.startswith("trigger"):
                    continue
                node = self.sim.nodes[ei]
                if node.name in self.hide or e.get("rendermode", "0") == "10" or not self.sim.visible(node):
                    continue
                T = np.eye(4)
                T[:3, :3] = angle_matrix(*[float(x) for x in e.get("angles", "0 0 0").split()])
                T[:3, 3] = e.origin
                mv = self.sim.matrix(node)
                if mv is not None:
                    T = mv @ T
                W = base @ T
            pr["world"].write(W.T.astype("f4").tobytes())
            self.bind(m)
            pr["lit"].value = 2 if m["full"] else 0
            pr["cull"].value = 0 if m["nocull"] or m["t1"] or m["mode"] == 3 else 1
            vao.render()
        pr["cull"].value = 0
        pr["refl"].value = 0.0
        for p in self.props:
            if p["sky"] != sky or p["name"].lower() in self.hide:
                continue
            node = self.sim.nodes[p["ent"]] if "ent" in p else None
            if node and not self.sim.visible(node):
                continue
            parts = p.get("baked") or self.model(p["model"], node.skin if node else p["skin"], p["body"])
            T = np.eye(4)
            T[:3, :3] = p["R"] * p.get("scale", 1)
            T[:3, 3] = p["o"]
            mv = self.sim.matrix(node) if node else None
            if mv is not None:
                T = mv @ T
            first = True
            for name, vao, n in parts:
                m = self.material(name)
                if (m["mode"] in (2, 3, 4)) != translucent:
                    continue
                if first:
                    pr["world"].write((base @ T).T.astype("f4").tobytes())
                    pr["cube"].write(np.asarray(p["light"][0], "f4").tobytes())
                    pr["sunCol"].value = tuple(float(x) for x in p["light"][1])
                    pr["sunDir"].value = tuple(float(x) for x in self.sun[0])
                    first = False
                self.bind(m)
                pr["refl"].value = 0.0
                pr["lit"].value = 2 if m["full"] else 3 if p.get("baked") else 1
                vao.render()
        if translucent:
            self.ctx.depth_mask = False
            pr["world"].write(base.T.astype("f4").tobytes())
            for name, vao, n, light, insky in self.overlays:
                if insky != sky:
                    continue
                m = self.material(name)
                if m["skip"]:
                    continue
                self.bind(m)
                if m["mode"] in (0, 1):
                    pr["mode"].value = 2
                pr["cube"].write(np.asarray(light[0], "f4").tobytes())
                pr["sunCol"].value = tuple(float(x) for x in light[1])
                pr["sunDir"].value = tuple(float(x) for x in self.sun[0])
                pr["lit"].value = 1
                pr["refl"].value = 0.0
                vao.render()
            self.ctx.depth_mask = True
            self._draw_sprites(sky, base, eye)
            if not sky:
                self._draw_beams(eye)
        else:
            pr["world"].write(base.T.astype("f4").tobytes())
            for name, vao, n, insky in self.ropes:
                if insky != sky:
                    continue
                pr["mode"].value = 0
                pr["two"].value = 0
                pr["lit"].value = 2
                pr["tint"].value = (0.02, 0.02, 0.02, 1)
                self.tex("cable/cable")[0].use(0)
                vao.render()

    def _draw_sprites(self, sky, base, eye):
        """env_sprite glows as additive billboards."""
        pr = self.prog
        R = self.view_right, self.view_up
        for i, e in enumerate(self.ents):
            if e.cls != "env_sprite":
                continue
            node = self.sim.nodes[i]
            if not self.sim.visible(node) or node.name in self.hide:
                continue
            o = np.array(e.origin)
            insky = self.skycam is not None and self._area_of(o) == self._area_of(self.skycam[0])
            if insky != sky:
                continue
            mv = self.sim.matrix(node)
            if mv is not None:
                o = (mv @ np.append(o, 1))[:3]
            mat = e.get("model", "").replace("materials/", "").replace(".vmt", "")
            m = self.material(mat)
            t, size = self.tex(m["t0"])
            h = size[0] * float(e.get("scale", 1) or 1) / 2
            c = o
            if not sky:  # pull towards the viewer like the engine's glow proxy
                d = np.asarray(eye) - o
                c = o + d / (np.linalg.norm(d) + 1e-6) * 8
            q = [c - R[0] * h - R[1] * h, c + R[0] * h - R[1] * h, c + R[0] * h + R[1] * h, c - R[0] * h + R[1] * h]
            uv = [(0, 1), (1, 1), (1, 0), (0, 0)]
            idx = [0, 1, 2, 0, 2, 3]
            a = np.array([[*q[j], 0, 0, 1, *uv[j], 0, 0, 0, 1, 1, 1] for j in idx], "f4")
            vao = self._vao(a)
            pr["world"].write(base.T.astype("f4").tobytes())
            pr["mode"].value, pr["two"].value, pr["lit"].value, pr["refl"].value = 4, 0, 2, 0.0
            rgb = [float(x) / 255 for x in e.get("rendercolor", "255 255 255").split()[:3]]
            pr["tint"].value = (*[x**2.2 for x in rgb], float(e.get("renderamt", 255)) / 255 * 0.8)
            t.use(0)
            self.ctx.blend_func = moderngl.ONE, moderngl.ONE
            vao.render()
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            vao.release()

    def _draw_beams(self, eye):
        """point_spotlight cones (a quarter of the colour at the lamp, fading out along the beam, plus a halo) and env_lightglow."""
        pr, eye = self.prog, np.asarray(eye, float)
        cone, glow = [], []
        for i, e in enumerate(self.ents):
            if e.cls not in ("point_spotlight", "env_lightglow"):
                continue
            o = np.array(e.origin)
            c = (np.array([float(x) for x in e.get("rendercolor", "255 255 255").split()[:3]]) / 255) ** 2.2
            far = np.linalg.norm(eye - o)
            if e.cls == "env_lightglow":
                near, full, out = (
                    float(e.get(k, d)) for k, d in (("mindist", 16), ("maxdist", 256), ("outermaxdist", 800))
                )
                a = np.clip((far - near) / (full - near), 0, 1) * (
                    np.clip(1 - (far - full) / max(1.0, out - full), 0, 1) if out > full else 1
                )
                if a > 0:
                    glow.append((o, float(e.get("horizontalglowsize", 30)), c * a))
                continue
            d = angle_matrix(*[float(x) for x in e.get("angles", "0 0 0").split()])[:, 0]
            b = o + d * float(e.get("spotlightlength", 256))
            s = np.cross(d, eye - o)
            if far < 3500 and np.linalg.norm(s) > 1:
                s /= np.linalg.norm(s)
                w = float(e.get("spotlightwidth", 64)) / 2
                q = [
                    (o - s * w * 0.5, 0, 0, 0.25),
                    (o + s * w * 0.5, 1, 0, 0.25),
                    (b + s * w, 1, 1, 0),
                    (b - s * w, 0, 1, 0),
                ]
                cone += [(*q[j][0], 0, 0, 1, q[j][1], q[j][2], 0, 0, 0, *(c * q[j][3])) for j in (0, 1, 2, 0, 2, 3)]
                glow.append((o, 30, c * 0.25))
        quads = []
        for o, r, c in glow:
            d = eye - o
            m = o + d / (np.linalg.norm(d) + 1e-6) * 8
            q = [
                (m - self.view_right * r - self.view_up * r, 0, 1),
                (m + self.view_right * r - self.view_up * r, 1, 1),
                (m + self.view_right * r + self.view_up * r, 1, 0),
                (m - self.view_right * r + self.view_up * r, 0, 0),
            ]
            quads += [(*q[j][0], 0, 0, 1, q[j][1], q[j][2], 0, 0, 0, *c) for j in (0, 1, 2, 0, 2, 3)]
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.ctx.depth_mask = False
        pr["world"].write(np.eye(4, dtype="f4").tobytes())
        for a, tex in ((cone, "sprites/glow_test02"), (quads, "sprites/light_glow03")):
            if a:
                pr["mode"].value, pr["two"].value, pr["lit"].value, pr["refl"].value, pr["tint"].value = (
                    4,
                    0,
                    3,
                    0.0,
                    (1, 1, 1, 1),
                )
                self.tex(tex)[0].use(0)
                vao = self._vao(np.array(a, "f4"))
                vao.render()
                vao.release()
        self.ctx.depth_mask = True
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def shoot(self, pos, pitch, yaw, fov=75, out=None, fog=True, expo=None, clipz=1e9, near=4.0, far=30000.0):
        w, h = self.size
        pos = np.asarray(pos, float)
        R = angle_matrix(pitch, yaw, 0)
        fwd = R[:, 0]
        self.fwd = fwd
        self.view_right, self.view_up = -R[:, 1], R[:, 2]
        V = look(pos, pos + fwd)
        vf = math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2) * h / w))
        P = persp(vf, w / h, near, far)
        self._begin()
        inv = V[:3, :3].T
        self.sky["inv"].write(inv.T.astype("f4").tobytes())
        self.sky["tanf"].value = (math.tan(math.radians(fov) / 2), math.tan(math.radians(vf) / 2))
        self.env.use(3)
        self.sky["env"].value = 3
        q = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        va = self.ctx.vertex_array(self.sky, [(q, "2f", "p")])
        self.ctx.disable(moderngl.DEPTH_TEST)
        va.render(moderngl.TRIANGLE_STRIP)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self._uniforms(expo, clipz)
        savefog = self.fog, self.skyfog
        if not fog:
            self.fog = self.skyfog = ((0, 0, 0, 0), (0, 1))
        if self.skycam is not None:
            o, s = self.skycam
            B = np.eye(4)
            B[:3, :3] *= s
            B[:3, 3] = -o * s
            self.prog["clipz"].value = 1e9
            self._draw_pass(True, P @ V, pos, False, B)
            self._draw_pass(True, P @ V, pos, True, B)
            self._clear_depth()
            self.prog["clipz"].value = clipz
        self._draw_pass(False, P @ V, pos, False, np.eye(4))
        self._draw_pass(False, P @ V, pos, True, np.eye(4))
        self.fog, self.skyfog = savefog
        return self._end(out)

    def ortho(self, cx, cy, span, clipz=1e9, out=None, expo=None):
        w, h = self.size
        eye = np.array([cx, cy, 6000.0])
        self.fwd = np.array([0, 0, -1.0])
        self.view_right, self.view_up = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        V = look(eye, eye + np.array([0, 0, -1.0]), up=(0, 1, 0))
        sx, sy = 2.0 / span, 2.0 / (span * h / w)
        P = np.array([[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, -2 / 16000.0, -1.0 + 0.0], [0, 0, 0, 1]])
        self._begin()
        self._uniforms(expo, clipz)
        savefog = self.fog
        self.fog = ((0, 0, 0, 0), (0, 1))
        self._draw_pass(False, P @ V, eye, False, np.eye(4))
        self._draw_pass(False, P @ V, eye, True, np.eye(4))
        self.fog = savefog
        return self._end(out)

    def _clear_depth(self):
        # draw nothing but reset depth: moderngl clears colour too, so use a fullscreen depth trick
        self.ctx.depth_func = "1"
        q = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        if not hasattr(self, "_dprog"):
            self._dprog = self.ctx.program(
                vertex_shader="#version 330\nin vec2 p; void main(){gl_Position=vec4(p,1.0,1.0);}",
                fragment_shader="#version 330\nout vec4 o; void main(){o=vec4(0);}",
            )
        va = self.ctx.vertex_array(self._dprog, [(q, "2f", "p")])
        self.msaa.color_mask = (False, False, False, False)
        va.render(moderngl.TRIANGLE_STRIP)
        self.msaa.color_mask = (True, True, True, True)
        self.ctx.depth_func = "<"

    def _begin(self):
        self.msaa.use()
        self.msaa.clear(0.25, 0.28, 0.32, 1.0, depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def _uniforms(self, expo, clipz):
        pr = self.prog
        pr["t0"].value, pr["t1"].value, pr["lm"].value, pr["env"].value = 0, 1, 2, 3
        self.lm.use(2)
        self.env.use(3)
        pr["expo"].value = expo if expo is not None else self.expo
        pr["clipz"].value = clipz
        pr["white"].value = 1 if getattr(self, "white", False) else 0

    def _end(self, out):
        self.ctx.copy_framebuffer(self.fbo, self.msaa)
        im = (
            Image.frombytes("RGBA", self.size, self.fbo.read(components=4))
            .transpose(Image.FLIP_TOP_BOTTOM)
            .convert("RGB")
        )
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            im.save(out)
        return im
