"""Offline BSP renderer (moderngl). Draws lightmapped world, displacements, brush entities, static/dynamic props,
overlays, ropes, water, 2D + 3D skybox and fog so the compiled map can be reviewed without launching the game."""

import math
import os
import re
import struct

import moderngl
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

from tf2_forge.render_material import (
    IDENTITY_UV_TRANSFORM,
    ITEM_PICKUP_MODELS,
    classify_vmt,
    extract_tonemap_settings,
    source_horizontal_fov,
)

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
uniform sampler2D t0; uniform sampler2D t1; uniform sampler2D lm; uniform samplerCube env; uniform sampler2D sim;
uniform sampler2D bm; uniform sampler2D refr;
uniform int mode;      // 0 opaque 1 alphatest 2 translucent 3 water 4 additive 5 refract
uniform int lit;       // 0 lightmap 1 vertex/ambient cube 2 fullbright 3 baked vertex colour
uniform int two; uniform float expo; uniform vec3 eye; uniform vec4 fog; uniform vec2 fogr; uniform vec3 cube[6];
uniform vec3 sunDir; uniform vec3 sunCol; uniform vec4 tint; uniform float refl; uniform vec3 watercol; uniform float clipz; uniform float clip_z_min;
uniform int water_cnt; uniform vec3 water_min[4]; uniform vec3 water_max[4]; uniform vec3 water_col[4]; uniform int eye_submerged;
uniform float time; uniform int white; uniform int cull; uniform int selfillum; uniform int has_sim;
uniform int has_bm; uniform int has_refr; uniform vec2 invres;
uniform int has_cubemaps; uniform float refr_amt; uniform int nofog;
uniform vec4 uvmat; uniform vec2 uvoff; uniform float alpharef;
in vec3 wp; in vec3 wn; in vec2 vuv; in vec2 vluv; in float va; in vec3 vcol; out vec4 o;
vec3 toLin(vec3 c){ return pow(max(c, vec3(0.0)), vec3(2.2)); }
void main(){
  if(wp.z>clipz || wp.z<clip_z_min) discard;
  if(cull==1 && dot(wn,eye-wp)<0.0) discard;                                  // the engine never draws the back of a brush face
  vec2 tuv = vec2(uvmat.x*vuv.x + uvmat.y*vuv.y + uvoff.x, uvmat.z*vuv.x + uvmat.w*vuv.y + uvoff.y);
  vec4 c=texture(t0,tuv);
  if(two==1){
    float bf = clamp(va, 0.0, 1.0);
    if(has_bm==1){
      vec2 bmt = texture(bm, tuv).rg;
      float b0 = clamp(bmt.g - bmt.r, 0.0, 1.0);
      float b1 = clamp(bmt.g + bmt.r, 0.0, 1.0);
      bf = bf <= 0.001 ? 0.0 : (bf >= 0.999 ? 1.0 : smoothstep(b0, max(b0 + 0.01, b1), bf));
    }
    vec4 d=texture(t1,tuv); c=mix(c,d,bf);
  }
  if(mode==1 && c.a<alpharef) discard;
  vec3 alb=toLin(c.rgb)*tint.rgb; if(white==1) alb=vec3(0.35); vec3 L; vec3 N=normalize(wn);
  if(lit==0) L=texture(lm,vluv).rgb;
  else if(lit==1){ vec3 s=N*N; L=s.x*(N.x>0?cube[0]:cube[1])+s.y*(N.y>0?cube[2]:cube[3])+s.z*(N.z>0?cube[4]:cube[5]);
     L+=sunCol*max(0.0,dot(N,-sunDir)); }
  else if(lit==3) L=vcol;
  else L=vec3(1.0);
  if(selfillum==1 && lit!=2){
    float sm = has_sim==1 ? texture(sim, tuv).r : c.a;
    L = mix(L, max(L, vec3(1.0)), clamp(sm, 0.0, 1.0));
  }
  vec3 col=alb*L*expo; float al=c.a*tint.a;
  vec3 V=normalize(wp-eye);
  if(mode==5){
     vec2 nm = (c.rg * 2.0 - vec2(1.0)) * c.a;
     vec2 off = nm * clamp(refr_amt, 0.01, 0.6) * 0.14;
     if(has_refr==1){
       vec2 base_uv = gl_FragCoord.xy*invres + off;
       vec3 acc = vec3(0.0);
       for(int ix=-2; ix<=2; ix++){
         for(int iy=-2; iy<=2; iy++){
           vec2 ruv = clamp(base_uv + vec2(float(ix), float(iy))*0.0015, vec2(0.002), vec2(0.998));
           acc += texture(refr, ruv).rgb;
         }
       }
       col = (acc / 25.0) * tint.rgb;
       al = 1.0;
     } else {
       col = tint.rgb * 0.15;
       al = 0.25;
     }
  } else if(mode==3){
     vec2 q=wp.xy/28.0;
     vec3 bn=normalize(vec3(
       sin(q.x*1.7+q.y*0.8)*0.08+sin(q.y*3.1-q.x*1.3)*0.06+cos(q.x*4.7+q.y*2.9)*0.035,
       cos(q.y*1.9-q.x*0.6)*0.08+sin(q.x*2.7+q.y*1.4)*0.06-sin(q.y*4.3-q.x*3.2)*0.035,
       1.0));
     bool beneath = (eye.z < wp.z - 0.5);
     if(beneath){
       if(has_refr==1){
         vec2 base_uv = gl_FragCoord.xy*invres + bn.xy*0.045;
         vec3 acc = vec3(0.0);
         for(int ix=-2; ix<=2; ix++){
           for(int iy=-2; iy<=2; iy++){
             vec2 ruv = clamp(base_uv + vec2(float(ix), float(iy))*0.004, vec2(0.002), vec2(0.998));
             acc += texture(refr, ruv).rgb;
           }
         }
         col = (acc / 25.0) * vec3(0.90, 1.0, 0.94);
         al = 1.0;
       } else {
         col = watercol*expo;
         al = 0.25;
       }
     } else {
       vec3 R=reflect(V,bn); R.z=abs(R.z); float f=0.04+0.96*pow(1.0-max(0.0,-V.z),3.0);
       vec3 envCol = has_cubemaps==1 ? toLin(texture(env,vec3(-R.y,R.z,-R.x)).rgb) : vec3(0.0);
       float reflW = has_cubemaps==1 ? clamp(f*0.16,0.02,0.24) : clamp(f*0.72,0.04,0.78);
       if(has_refr==1){
         vec2 base_uv = gl_FragCoord.xy*invres + bn.xy*0.032;
         vec3 acc = vec3(0.0);
         for(int ix=-2; ix<=2; ix++){
           for(int iy=-2; iy<=2; iy++){
             vec2 ruv = clamp(base_uv + vec2(float(ix), float(iy))*0.0015, vec2(0.002), vec2(0.998));
             acc += texture(refr, ruv).rgb;
           }
         }
         vec3 refrCol = acc / 25.0;
         col = mix(refrCol*tint.rgb, envCol, reflW);
         al = 1.0;
       } else {
         col=mix(watercol*expo, envCol, reflW);
         al=clamp(0.62+0.20*f,0.62,0.84);
       }
     }
  }
  else if(refl>0.0 && has_cubemaps==1){ vec3 R=reflect(V,N); col+=toLin(texture(env,vec3(-R.y,R.z,-R.x)).rgb)*refl; }
  bool in_water_vol = false;
  if(mode!=3 && mode!=5 && eye_submerged==0 && water_cnt>0){
    for(int wi=0; wi<4; wi++){
      if(wi>=water_cnt) break;
      if(wp.x>=water_min[wi].x && wp.x<=water_max[wi].x && wp.y>=water_min[wi].y && wp.y<=water_max[wi].y && wp.z>=water_min[wi].z-4.0 && wp.z<water_max[wi].z && eye.z>water_max[wi].z){
        float wz = water_max[wi].z;
        float d_w = ((wz - wp.z) / max(1e-3, eye.z - wp.z)) * distance(wp, eye);
        float wf = clamp(d_w / 350.0 - 0.05, 0.0, 1.0);
        col = mix(col, water_col[wi] * expo, wf);
        in_water_vol = true;
        break;
      }
    }
  }
  if(nofog==0 && !in_water_vol){
    float d=1.0/max(gl_FragCoord.w,1e-6);
    float fg=min(fog.a, clamp((d-fogr.x)/max(1.0,fogr.y-fogr.x),0.0,1.0));
    fg=fg*fg;
    if(mode==4) col*= (1.0-fg); else col=mix(col,toLin(fog.rgb),fg);
  }
  if(mode==4) col*=al;
  o=vec4(max(col, vec3(0.0)), (mode==2||mode==3||mode==4||mode==5)?al:1.0);
}"""

SKY_VS = """#version 330
in vec2 p; out vec2 q; void main(){ q=p; gl_Position=vec4(p,0.9999,1); }"""
SKY_FS = """#version 330
uniform mat3 inv; uniform vec2 tanf; uniform samplerCube env; in vec2 q; out vec4 o;
void main(){ vec3 d=normalize(inv*vec3(q*tanf,-1.0)); vec3 c=texture(env,vec3(-d.y,d.z,-d.x)).rgb; o=vec4(pow(max(c, vec3(0.0)), vec3(2.2)),1); }"""

SKIP_CLASSES = {
    "func_nav_blocker",
    "func_areaportal",
    "func_areaportalwindow",
    "func_occluder",
    "func_nobuild",
    "func_respawnroom",
    "func_regenerate",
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
            [self.ctx.renderbuffer(size, 4, samples=4, dtype="f2")], self.ctx.depth_renderbuffer(size, samples=4)
        )
        self.fbo = self.ctx.framebuffer([self.ctx.texture(size, 4, dtype="f2")])
        self.refr_tex = self.ctx.texture(size, 4, dtype="f2")
        self.refr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.refr_fbo = self.ctx.framebuffer([self.refr_tex])
        self.texcache, self.matcache, self.modelcache, self.meshes, self.partvb = {}, {}, {}, {}, {}
        self.has_cubemaps = len(b.lump("CUBEMAPS")) > 0
        self.ents = b.entities()
        self.hide = set()
        self.sim = Sim(b)
        self._load_env()
        self._load_vis_and_water()
        self._load_faces()
        self.tonemap = extract_tonemap_settings(self.ents, is_hdr=self.hdr)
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
        self.point_lights = []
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
            elif e.cls in ("light", "light_spot"):
                try:
                    raw = e.get("_lighthdr", "-1 -1 -1 1").split()
                    col = [float(x) for x in raw]
                    if len(col) < 3 or col[0] < 0:
                        col = [float(x) for x in e.get("_light", "255 255 255 200").split()]
                    bri = col[3] if len(col) >= 4 else 200.0
                    if bri > 1.0:
                        lin_c = (np.clip(np.array(col[:3]) / 255.0, 0.0, 1.0) ** 2.2) * (bri / 255.0)
                        is_spot = e.cls == "light_spot"
                        sdir = np.array([0.0, 0.0, -1.0])
                        ic, oc = -1.0, -1.0
                        if is_spot:
                            ang = [float(x) for x in e.get("angles", "0 0 0").split()]
                            sp = float(e.get("pitch", str(ang[0])))
                            sy = ang[1] if len(ang) > 1 else 0.0
                            pr, yr = math.radians(sp), math.radians(sy)
                            sdir = np.array([math.cos(yr) * math.cos(pr), math.sin(yr) * math.cos(pr), math.sin(pr)])
                            ic = math.cos(math.radians(float(e.get("_inner_cone", "30"))))
                            oc = math.cos(math.radians(float(e.get("_cone", "50"))))
                        self.point_lights.append((np.array(e.origin, float), lin_c, is_spot, sdir, ic, oc))
                except (ValueError, IndexError):
                    pass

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
        v = load_vmt(self.fs, name)
        if v is None:
            m = {
                "mode": 0,
                "t0": "__missing__",
                "t1": None,
                "tint": (1, 1, 1, 1),
                "refl": 0.0,
                "water": (0.1**2.2, 0.25**2.2, 0.25**2.2),
                "refr_amt": 0.0,
                "nofog": False,
                "alpharef": 0.5,
                "uvxform": IDENTITY_UV_TRANSFORM,
                "full": False,
                "self": False,
                "sim": None,
                "skip": ("/tools/" in "/" + name or name.startswith("tools")),
                "nocull": False,
            }
            self.matcache[name] = m
            return m
        sh, p = v
        spec = classify_vmt(name, sh, p)
        m = {
            "mode": spec.mode,
            "t0": spec.basetexture,
            "t1": spec.basetexture2,
            "bm": spec.blendmodulatetexture,
            "tint": spec.tint_linear(),
            "refl": spec.reflect if self.has_cubemaps else 0.0,
            "water": spec.water_color_linear(),
            "uw_overlay": spec.underwater_overlay,
            "bottom_mat": spec.bottom_material,
            "refr_amt": spec.refract_amount,
            "nofog": spec.nofog,
            "alpharef": spec.alpha_ref,
            "uvxform": spec.uv_transform,
            "full": spec.unlit,
            "self": spec.selfillum,
            "sim": spec.selfillummask,
            "skip": spec.skip,
            "nocull": spec.nocull,
        }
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
        if m.get("sim"):
            self.tex(m["sim"])[0].use(4)
            self.prog["has_sim"].value = 1
        else:
            self.prog["has_sim"].value = 0
        if m.get("bm"):
            self.tex(m["bm"])[0].use(5)
            self.prog["has_bm"].value = 1
        else:
            self.prog["has_bm"].value = 0
        self.prog["two"].value = 1 if m["t1"] else 0
        self.prog["mode"].value = m["mode"]
        self.prog["tint"].value = m["tint"]
        self.prog["refl"].value = m["refl"] if self.has_cubemaps else 0.0
        self.prog["watercol"].value = m["water"]
        self.prog["refr_amt"].value = float(m.get("refr_amt", 0.0))
        self.prog["nofog"].value = 1 if m.get("nofog") else 0
        self.prog["selfillum"].value = 1 if m.get("self") else 0
        self.prog["alpharef"].value = float(m.get("alpharef", 0.5))
        ux = m.get("uvxform", IDENTITY_UV_TRANSFORM)
        self.prog["uvmat"].value = (float(ux[0]), float(ux[1]), float(ux[2]), float(ux[3]))
        self.prog["uvoff"].value = (float(ux[4]), float(ux[5]))

    def _load_vis_and_water(self):
        """Flood-fill BSP VISIBILITY clusters into connected components + collect merged water volumes."""
        self.cluster_comp = {}
        vis = self.bsp.lump("VISIBILITY")
        if len(vis) >= 4:
            nc = struct.unpack_from("<i", vis, 0)[0]
            if 0 < nc <= 65536 and 4 + nc * 8 <= len(vis):
                parent = list(range(nc))

                def find(x):
                    while parent[x] != x:
                        parent[x] = parent[parent[x]]
                        x = parent[x]
                    return x

                def union(a, b):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb

                for c in range(nc):
                    pvs_ofs = struct.unpack_from("<i", vis, 4 + c * 8)[0]
                    if pvs_ofs < 0 or pvs_ofs >= len(vis):
                        continue
                    p = pvs_ofs
                    cl = 0
                    while cl < nc and p < len(vis):
                        b = vis[p]
                        p += 1
                        if b == 0:
                            if p >= len(vis):
                                break
                            cl += vis[p] * 8
                            p += 1
                        else:
                            for bit in range(8):
                                if (b & (1 << bit)) and cl + bit < nc:
                                    union(c, cl + bit)
                            cl += 8
                for c in range(nc):
                    self.cluster_comp[c] = find(c)

        # Collect merged water volumes from LEAFWATERDATA + LEAFS (up to 4 volumes for depth-based water fog)
        self.water_vols = []
        leafs = self.bsp.leafs()
        lwd = self.bsp.arr("LEAFWATERDATA", [("sz", "<f4"), ("mz", "<f4"), ("ti", "<i2"), ("pad", "<i2")])
        self._lwd = lwd
        if len(lwd) > 0:
            ti, td, names = self.bsp.texinfo(), self.bsp.texdata(), self.bsp.texnames()
            sky_area = self._area_of(self.skycam[0]) if self.skycam is not None else -1
            groups = {}
            for lf in leafs:
                lw_id = int(lf["waterdata"])
                if 0 <= lw_id < len(lwd) and not (int(lf["contents"]) & 1):
                    if sky_area >= 0 and (int(lf["areaflags"]) & 0x1FF) == sky_area:
                        continue
                    mn = lf["mins"].astype(float)
                    mx = lf["maxs"].astype(float)
                    if lw_id not in groups:
                        groups[lw_id] = [mn.copy(), mx.copy()]
                    else:
                        groups[lw_id][0] = np.minimum(groups[lw_id][0], mn)
                        groups[lw_id][1] = np.maximum(groups[lw_id][1], mx)
            for lw_id, (mn, mx) in sorted(groups.items()):
                sz = float(lwd[lw_id]["sz"])
                mx[2] = sz
                wcol = (0.10**2.2, 0.25**2.2, 0.25**2.2)
                tidx = int(lwd[lw_id]["ti"])
                if 0 <= tidx < len(ti):
                    mname = names[td[ti[tidx]["texdata"]]["name"]].lower()
                    wcol = self.material(mname)["water"]
                self.water_vols.append((mn.astype(np.float32), mx.astype(np.float32), np.asarray(wcol, np.float32)))

    def _comp_of(self, p):
        if not self.cluster_comp:
            return -1
        li = self.leaf_at(np.asarray(p, float))
        cl = int(self.bsp.leafs()[li]["cluster"])
        return self.cluster_comp.get(cl, -1) if cl >= 0 else -1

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
        # sky area + face -> (comp, leaf_center, leafface_idx) map via LEAFFACES
        self.sky_faces = set()
        face_comp = {}
        face_leaf_info = {}
        lf_arr = b.arr("LEAFFACES", "<u2")
        leafs_arr = b.leafs()
        sky_area = self._area_of(self.skycam[0]) if self.skycam is not None else -1
        for leaf in leafs_arr:
            cl = int(leaf["cluster"])
            if cl < 0:
                continue
            first = int(leaf["firstleafface"])
            cnt = int(leaf["numleaffaces"])
            if cnt <= 0 or first + cnt > len(lf_arr):
                continue
            is_sky_leaf = sky_area >= 0 and (int(leaf["areaflags"]) & 0x1FF) == sky_area
            comp = self.cluster_comp.get(cl, -1)
            lctr = (leaf["mins"].astype(float) + leaf["maxs"].astype(float)) * 0.5
            for k in range(cnt):
                fi_k = int(lf_arr[first + k])
                if is_sky_leaf:
                    self.sky_faces.add(fi_k)
                if fi_k not in face_comp and comp >= 0:
                    face_comp[fi_k] = comp
                if fi_k not in face_leaf_info:
                    face_leaf_info[fi_k] = (lctr, first + k)
        self.batches = []  # (kind, modelidx, comp, matname, vao, count)
        self.trans_batches = []  # (kind, modelidx, comp, leaf_ctr, lf_idx, matname, vao, count, centroid)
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
            fcomp = face_comp.get(fi, -1)
            if fcomp < 0 and owner[fi] == 0:
                fcomp = self._comp_of(P.mean(0) + n * 4.0)
            lctr, lf_idx = face_leaf_info.get(fi, (P.mean(0).astype(float), fi))
            key = ("sky" if (sky and owner[fi] == 0) else "world", int(owner[fi]), fcomp if owner[fi] == 0 else -1, name)
            if mat["mode"] in (2, 3, 4, 5):
                self.trans_batches.append((key[0], key[1], key[2], lctr, lf_idx, name, self._vao(data[idx]), len(idx), P.mean(0).astype(float)))
            else:
                acc.setdefault(key, []).append(data[idx])
            self.tri_count += len(idx) // 3
        self.lm = self.ctx.texture((AT, AT), 3, atlas.astype("f2").tobytes(), dtype="f2")
        self.lm.filter = (moderngl.LINEAR, moderngl.LINEAR)
        for (kind, mi, fcomp, name), arrs in acc.items():
            a = np.concatenate(arrs)
            self.batches.append((kind, mi, fcomp, name, self._vao(a), len(a)))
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

    def _init_brush_sky_data(self):
        if hasattr(self, "_bsky"):
            return
        b = self.bsp
        lb = b.arr("LEAFBRUSHES", "<u2")
        br = b.brushes()
        bs = b.brushsides()
        ti_flags = b.texinfo()["flags"]
        leafs = b.leafs()
        pl = b.planes()
        self._bsky = (leafs, lb, br, bs, ti_flags, pl["n"].astype(float), pl["d"].astype(float))

    def _hit_is_sky_brush(self, li, q):
        self._init_brush_sky_data()
        leafs, lb, br, bs, ti_flags, pn, pd = self._bsky
        lf = leafs[li]
        flb, nlb = int(lf["firstleafbrush"]), int(lf["numleafbrushes"])
        if nlb == 0 or flb + nlb > len(lb):
            return False
        hit_sky = False
        hit_non_sky = False
        for k in range(flb, flb + nlb):
            bi = int(lb[k])
            if bi >= len(br):
                continue
            b_rec = br[bi]
            if not (int(b_rec["contents"]) & 1):
                continue
            fs, ns = int(b_rec["firstside"]), int(b_rec["numsides"])
            if fs < 0 or fs + ns > len(bs):
                continue
            inside = True
            has_sky_side = False
            for si in range(fs, fs + ns):
                side = bs[si]
                pidx = int(side["planenum"])
                if pidx < len(pn) and float(pn[pidx] @ q - pd[pidx]) > 1.5:
                    inside = False
                    break
                tidx = int(side["texinfo"])
                if 0 <= tidx < len(ti_flags) and (int(ti_flags[tidx]) & 0x6):
                    has_sky_side = True
            if inside:
                if has_sky_side:
                    hit_sky = True
                else:
                    hit_non_sky = True
        return hit_sky and not hit_non_sky

    def _underwater_info(self, eye):
        """Return `(is_submerged, uw_tint_linear_or_None)` when eye is inside a water leaf below its surface."""
        leafs = self.bsp.leafs()
        li = self.leaf_at(np.asarray(eye, float))
        if 0 <= li < len(leafs):
            lw_id = int(leafs[li]["waterdata"])
            if lw_id >= 0:
                if not hasattr(self, "_lwd"):
                    self._lwd = self.bsp.arr("LEAFWATERDATA", [("sz", "<f4"), ("mz", "<f4"), ("ti", "<i2"), ("pad", "<i2")])
                if lw_id < len(self._lwd):
                    sz = float(self._lwd[lw_id]["sz"])
                    if float(eye[2]) < sz:
                        uw_tint = None
                        tidx = int(self._lwd[lw_id]["ti"])
                        try:
                            ti, td, names = self.bsp.texinfo(), self.bsp.texdata(), self.bsp.texnames()
                            if 0 <= tidx < len(ti):
                                mname = names[td[ti[tidx]["texdata"]]["name"]].lower()
                                m = self.material(mname)
                                ov = m.get("uw_overlay")
                                if ov:
                                    om = self.material(ov)
                                    uw_tint = tuple(float(c) for c in om["tint"][:3])
                        except Exception:
                            pass
                        return True, uw_tint
        return False, None

    def sun_visible(self, p):
        d = -self.sun[0]
        L = self.bsp.leafs()["contents"]
        prev_t = 0.0
        for t in list(range(12, 400, 12)) + list(range(400, 3000, 48)):
            q = p + d * t
            li = self.leaf_at(q)
            if L[li] & 1:
                lo, hi = prev_t, float(t)
                for _ in range(4):
                    mid = 0.5 * (lo + hi)
                    if L[self.leaf_at(p + d * mid)] & 1:
                        hi = mid
                    else:
                        lo = mid
                hit_q = p + d * (hi + 0.5)
                hit_li = self.leaf_at(hit_q)
                return self._hit_is_sky_brush(hit_li, hit_q)
            prev_t = float(t)
        return True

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

    def _point_visible(self, a, b):
        diff = b - a
        dist = float(np.linalg.norm(diff))
        if dist < 8.0:
            return True
        step = max(24.0, dist / 16.0)
        d = diff / dist
        L = self.bsp.leafs()["contents"]
        t = 16.0
        while t < dist - 16.0:
            if L[self.leaf_at(a + d * t)] & 1:
                return False
            t += step
        return True

    def _light_for(self, p, *, include_local=False):
        p = np.asarray(p, float)
        cube = self.ambient_cube(p).copy()
        if include_local and getattr(self, "point_lights", None):
            contribs = []
            for lo, lcol, is_spot, sdir, ic, oc in self.point_lights:
                v = lo - p
                dist = float(np.linalg.norm(v))
                if dist > 900.0 or dist < 1.0:
                    continue
                ldir = v / dist
                spot = 1.0
                if is_spot:
                    c = float(np.dot(-ldir, sdir))
                    if c <= oc:
                        continue
                    spot = min(1.0, max(0.0, (c - oc) / max(1e-4, ic - oc)))
                atten = min(4.0, 10000.0 / max(100.0, dist * dist)) * spot
                rad = lcol * atten
                score = float(rad.max())
                if score > 0.02:
                    contribs.append((score, lo, ldir, rad))
            contribs.sort(key=lambda item: item[0], reverse=True)
            used = 0
            for _score, lo, ldir, rad in contribs:
                if used >= 4:
                    break
                if not self._point_visible(p, lo):
                    continue
                used += 1
                # Project directional light onto the 6 cube axes (+X, -X, +Y, -Y, +Z, -Z)
                if ldir[0] > 0:
                    cube[0] += rad * ldir[0]
                else:
                    cube[1] += rad * (-ldir[0])
                if ldir[1] > 0:
                    cube[2] += rad * ldir[1]
                else:
                    cube[3] += rad * (-ldir[1])
                if ldir[2] > 0:
                    cube[4] += rad * ldir[2]
                else:
                    cube[5] += rad * (-ldir[2])
        sun = self.sun[1] if self.sun_visible(p) else np.zeros(3)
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
                    "comp": self._comp_of(q),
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
                if e.cls in ITEM_PICKUP_MODELS:
                    mdl = ITEM_PICKUP_MODELS[e.cls]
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
                        "light": self._light_for(q, include_local=True),
                        "sky": insky,
                        "comp": self._comp_of(q),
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
            render_order = (_fc >> 14) & 0x3
            self.overlays.append((render_order, i, name, self._vao(a), 6, self._light_for(q, include_local=True), insky, self._comp_of(q)))
        self.overlays.sort(key=lambda item: (item[0], item[1]))

    def _load_ropes(self):
        self.ropes = []
        by = {}
        for e in self.ents:
            if e.cls in ("move_rope", "keyframe_rope") and e.get("targetname"):
                by[e["targetname"].lower()] = e
        for e in self.ents:
            if e.cls in ("move_rope", "keyframe_rope") and e.get("nextkey", "").lower() in by:
                a, c = np.array(e.origin), np.array(by[e["nextkey"].lower()].origin)
                slack = float(e.get("slack", 25)) - 55  # tuned to match live Source rope sag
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
                self.ropes.append((e.get("ropematerial", "cable/cable"), self._vao(arr), m, insky, self._comp_of(a)))

    # -- drawing ------------------------------------------------------------------------
    def _draw_pass(self, sky, mvp, eye, translucent, base):
        pr = self.prog
        pr["mvp"].write(mvp.T.astype("f4").tobytes())
        pr["eye"].value = tuple(float(x) for x in eye)
        submerged, _uw_tint = (False, None) if sky else self._underwater_info(eye)
        uw_fog = ((0.0, 0.0, 0.0, 0.0), (0.0, 1.0)) if submerged else None
        self._fogset(self.skyfog if sky else (uw_fog or self.fog), self.fwd)
        pr["eye_submerged"].value = 1 if (submerged or sky) else 0
        eye_comp = -1 if sky else self._comp_of(eye)
        if translucent:
            self.msaa.depth_mask = False
            eye_arr = np.asarray(eye, float)
            water_items = []
            glass_items = []
            for kind, mi, fcomp, lctr, lf_idx, name, vao, n, center in self.trans_batches:
                if (kind == "sky") != sky:
                    continue
                if not sky and eye_comp >= 0 and fcomp >= 0 and fcomp != eye_comp:
                    continue
                m = self.material(name)
                W = base
                c_world = center
                sort_leaf_d2 = float(np.sum((lctr - eye_arr) ** 2))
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
                    c_world = (W @ np.append(center, 1.0))[:3]
                    sort_leaf_d2 = float(np.sum((c_world - eye_arr) ** 2))
                elif sky:
                    c_world = (base @ np.append(center, 1.0))[:3]
                    sort_leaf_d2 = float(np.sum((c_world - eye_arr) ** 2))
                dist2 = float(np.sum((c_world - eye_arr) ** 2))
                # World panes sort by leaf distance back-to-front, then reverse LEAFFACES order within a leaf (matches TF2)
                sort_key = (sort_leaf_d2, float(lf_idx)) if mi == 0 else (dist2, float(lf_idx))
                entry = (sort_key, float(c_world[2]), W, m, vao)
                if m["mode"] == 3:
                    water_items.append(entry)
                else:
                    glass_items.append(entry)

            glass_items.sort(key=lambda it: it[0], reverse=True)
            water_items.sort(key=lambda it: it[0], reverse=True)
            orig_clipz = float(pr["clipz"].value)

            def _refresh_refr():
                if not sky:
                    self.ctx.copy_framebuffer(self.refr_fbo, self.msaa)
                    self.msaa.use()
                    self.refr_tex.use(6)

            def _draw_glass_slice(z_min, z_max):
                pr["clip_z_min"].value = float(z_min)
                pr["clipz"].value = float(z_max)
                for _sk, _cz, W, m, vao in glass_items:
                    pr["world"].write(W.T.astype("f4").tobytes())
                    self.bind(m)
                    pr["lit"].value = 2 if m["full"] else 0
                    pr["cull"].value = 0 if m["nocull"] or m["t1"] else 1
                    if m["mode"] == 4:
                        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
                    else:
                        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                    vao.render()
                self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

            if water_items and not sky:
                water_z = min(water_items, key=lambda it: abs(it[1] - eye_arr[2]))[1]
                above = eye_arr[2] >= water_z
                # 1. Far-side translucents clipped at exact water plane (zero overlap)
                if glass_items:
                    if above:
                        _draw_glass_slice(-1e9, min(orig_clipz, water_z))
                    else:
                        _draw_glass_slice(water_z + 1e-4, orig_clipz)
                # 2. Refresh refraction texture with far-side glass included
                _refresh_refr()
                # 3. Draw water surface(s)
                pr["clip_z_min"].value = -1e9
                pr["clipz"].value = orig_clipz
                for _sk, _cz, W, m, vao in water_items:
                    pr["world"].write(W.T.astype("f4").tobytes())
                    self.bind(m)
                    pr["lit"].value = 2 if m["full"] else 0
                    pr["cull"].value = 0 if m["nocull"] else 1
                    vao.render()
                # 4. Near-side translucents (do NOT refresh refr between glass panes; only refresh once after water if near Refract exists)
                if glass_items:
                    if any(it[3]["mode"] == 5 for it in glass_items):
                        _refresh_refr()
                    if above:
                        _draw_glass_slice(water_z + 1e-4, orig_clipz)
                    else:
                        _draw_glass_slice(-1e9, min(orig_clipz, water_z))
                pr["clip_z_min"].value = -1e9
                pr["clipz"].value = orig_clipz
            else:
                for _sk, _cz, W, m, vao in water_items:
                    pr["world"].write(W.T.astype("f4").tobytes())
                    self.bind(m)
                    pr["lit"].value = 2 if m["full"] else 0
                    pr["cull"].value = 0 if m["nocull"] else 1
                    vao.render()
                if glass_items:
                    _draw_glass_slice(-1e9, orig_clipz)
                pr["clip_z_min"].value = -1e9
                pr["clipz"].value = orig_clipz
        else:
            for kind, mi, fcomp, name, vao, n in self.batches:
                if (kind == "sky") != sky:
                    continue
                if not sky and eye_comp >= 0 and fcomp >= 0 and fcomp != eye_comp:
                    continue
                m = self.material(name)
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
                    if not sky and eye_comp >= 0:
                        ecomp = self._comp_of(e.origin)
                        if ecomp >= 0 and ecomp != eye_comp:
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
                pr["cull"].value = 0 if m["nocull"] or m["t1"] else 1
                vao.render()
        pr["cull"].value = 0
        pr["refl"].value = 0.0
        for p in self.props:
            if p["sky"] != sky or p["name"].lower() in self.hide:
                continue
            if not sky and eye_comp >= 0 and p.get("comp", -1) >= 0 and p["comp"] != eye_comp:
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
                if (m["mode"] in (2, 3, 4, 5)) != translucent:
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
            self.msaa.depth_mask = True
            self._draw_sprites(sky, base, eye)
            if not sky:
                self._draw_beams(eye)
        else:
            # Draw overlays at the end of the opaque pass so glass and water cleanly cover/refract them
            self.msaa.depth_mask = False
            self.ctx.depth_func = "<="
            pr["world"].write(base.T.astype("f4").tobytes())
            for _ro, _oi, name, vao, n, light, insky, ocomp in self.overlays:
                if insky != sky:
                    continue
                if not sky and eye_comp >= 0 and ocomp >= 0 and ocomp != eye_comp:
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
            self.ctx.depth_func = "<"
            self.msaa.depth_mask = True
            pr["world"].write(base.T.astype("f4").tobytes())
            for name, vao, n, insky, rcomp in self.ropes:
                if insky != sky:
                    continue
                if not sky and eye_comp >= 0 and rcomp >= 0 and rcomp != eye_comp:
                    continue
                pr["mode"].value = 0
                pr["two"].value = 0
                pr["lit"].value = 2
                pr["selfillum"].value = 0
                pr["uvmat"].value = (1.0, 0.0, 0.0, 1.0)
                pr["uvoff"].value = (0.0, 0.0)
                pr["alpharef"].value = 0.5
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
            pr["mode"].value, pr["two"].value, pr["lit"].value, pr["refl"].value, pr["selfillum"].value = 4, 0, 2, 0.0, 0
            pr["uvmat"].value = (1.0, 0.0, 0.0, 1.0)
            pr["uvoff"].value = (0.0, 0.0)
            pr["alpharef"].value = 0.5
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
                glow.append((o, 44, c * 0.65))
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
        self.msaa.depth_mask = False
        pr["world"].write(np.eye(4, dtype="f4").tobytes())
        for a, tex in ((cone, "sprites/glow_test02"), (quads, "sprites/light_glow03")):
            if a:
                pr["mode"].value, pr["two"].value, pr["lit"].value, pr["refl"].value, pr["selfillum"].value, pr["tint"].value = (
                    4,
                    0,
                    3,
                    0.0,
                    0,
                    (1, 1, 1, 1),
                )
                pr["uvmat"].value = (1.0, 0.0, 0.0, 1.0)
                pr["uvoff"].value = (0.0, 0.0)
                pr["alpharef"].value = 0.5
                self.tex(tex)[0].use(0)
                vao = self._vao(np.array(a, "f4"))
                vao.render()
                vao.release()
        self.msaa.depth_mask = True
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def shoot(self, pos, pitch, yaw, fov=75, out=None, fog=True, expo=None, clipz=1e9, near=4.0, far=30000.0, source_fov=False, force_exposure=None):
        w, h = self.size
        pos = np.asarray(pos, float)
        R = angle_matrix(pitch, yaw, 0)
        fwd = R[:, 0]
        self.fwd = fwd
        self.view_right, self.view_up = -R[:, 1], R[:, 2]
        V = look(pos, pos + fwd)
        hfov = source_horizontal_fov(fov, w / h) if source_fov else float(fov)
        vf = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * h / w))
        P = persp(vf, w / h, near, far)
        self._begin()
        inv = V[:3, :3].T
        self.sky["inv"].write(inv.T.astype("f4").tobytes())
        self.sky["tanf"].value = (math.tan(math.radians(hfov) / 2), math.tan(math.radians(vf) / 2))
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
        self.ctx.copy_framebuffer(self.refr_fbo, self.msaa)
        self.msaa.use()
        self.refr_tex.use(6)
        self.prog["has_refr"].value = 1
        self._draw_pass(False, P @ V, pos, True, np.eye(4))
        self.prog["has_refr"].value = 0
        self.fog, self.skyfog = savefog
        _sub, uw_tint = self._underwater_info(pos)
        return self._end(out, uw_tint=uw_tint, force_exposure=force_exposure)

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
        self.msaa.depth_mask = True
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
        self.msaa.depth_mask = True
        # Linearize background clear color so ortho plans keep consistent sRGB backdrop after gamma encode
        self.msaa.clear(0.25**2.2, 0.28**2.2, 0.32**2.2, 1.0, depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def _uniforms(self, expo, clipz):
        pr = self.prog
        pr["t0"].value, pr["t1"].value, pr["lm"].value, pr["env"].value, pr["sim"].value = 0, 1, 2, 3, 4
        pr["bm"].value, pr["refr"].value = 5, 6
        pr["has_bm"].value, pr["has_refr"].value = 0, 0
        pr["has_cubemaps"].value = 1 if self.has_cubemaps else 0
        pr["refr_amt"].value = 0.0
        pr["nofog"].value = 0
        pr["invres"].value = (1.0 / max(1, self.size[0]), 1.0 / max(1, self.size[1]))
        self.lm.use(2)
        self.env.use(3)
        pr["expo"].value = expo if expo is not None else self.expo
        pr["clipz"].value = clipz
        pr["clip_z_min"].value = -1e9
        pr["eye_submerged"].value = 0
        wvols = getattr(self, "water_vols", [])[:4]
        pr["water_cnt"].value = len(wvols)
        if wvols:
            wmin = np.zeros((4, 3), np.float32)
            wmax = np.zeros((4, 3), np.float32)
            wcol = np.zeros((4, 3), np.float32)
            for wi, (mn, mx, wc) in enumerate(wvols):
                wmin[wi], wmax[wi], wcol[wi] = mn, mx, wc
            pr["water_min"].write(wmin.tobytes())
            pr["water_max"].write(wmax.tobytes())
            pr["water_col"].write(wcol.tobytes())
        pr["white"].value = 1 if getattr(self, "white", False) else 0

    def _end(self, out, uw_tint=None, force_exposure=None):
        self.ctx.copy_framebuffer(self.fbo, self.msaa)
        w, h = self.size
        hdr = (
            np.frombuffer(self.fbo.read(components=4, dtype="f4"), dtype=np.float32)
            .reshape(h, w, 4)[::-1, :, :3]
            .copy()
        )
        hdr = np.maximum(hdr, 0.0)
        tm = getattr(self, "tonemap", {})
        bloom_scale = float(tm.get("bloom_scale", 0.0))
        if self.hdr and not getattr(self, "white", False):
            if force_exposure is not None:
                auto_exp = float(force_exposure)
            else:
                lum = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
                # Box-downsample to 80x45 (matching WebGL expFbo) then meter central 90%x85% p98 luminance
                bh_m, bw_m = min(45, max(1, h)), min(80, max(1, w))
                sh, sw = max(1, h // bh_m), max(1, w // bw_m)
                lum_ds = lum[: bh_m * sh, : bw_m * sw].reshape(bh_m, sh, bw_m, sw).mean(axis=(1, 3))
                y0, y1 = int(bh_m * 0.075), max(int(bh_m * 0.075) + 1, int(bh_m * 0.925))
                x0, x1 = int(bw_m * 0.05), max(int(bw_m * 0.05) + 1, int(bw_m * 0.95))
                p98 = float(np.percentile(lum_ds[y0:y1, x0:x1], 98.0))
                ae_min = float(tm.get("auto_exposure_min", 0.5))
                ae_max = float(tm.get("auto_exposure_max", 2.0))
                auto_exp = max(ae_min, min(ae_max, 0.60 / max(p98, 0.04)))
            hdr *= auto_exp
        if uw_tint is not None and not getattr(self, "white", False):
            hdr *= np.asarray(uw_tint, dtype=np.float32)[None, None, :]
        # TF2 gamma-space unthresholded bloom (matches Source HDR bloom behaviour)
        g = np.clip(hdr, 0.0, 1.0) ** (1.0 / 2.2)
        if self.hdr and uw_tint is None and bloom_scale > 0.01 and not getattr(self, "white", False) and w >= 8 and h >= 8:
            ds = 4
            hh, ww = h // ds, w // ds
            small = g[: hh * ds, : ww * ds].reshape(hh, ds, ww, ds, 3).mean(axis=(1, 3))
            luma = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
            q = small * (np.maximum(luma, 0.0) ** 1.2)[..., None]
            sigma = 2.4 * (ww / 320.0)
            blurred = gaussian_filter(q, sigma=(sigma, sigma, 0.0))
            up = zoom(blurred, (h / hh, w / ww, 1.0), order=1)
            g = np.clip(g + up[:h, :w, :3] * bloom_scale, 0.0, 1.0)
        im = Image.fromarray(np.clip(g * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            im.save(out)
        return im
