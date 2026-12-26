"""Contact sheets of stock TF2 materials and models, so assets are chosen by eye and not by filename."""

import math

import moderngl
import numpy as np
from PIL import Image, ImageDraw

from .files import ASSET_ERRORS
from .mdl import MDL
from .vtf import VTF, load_vmt, tex_path


def tex_image(fs, mat, maxdim=256):
    v = load_vmt(fs, mat)
    if v is None:
        return None, None, None
    sh, p = v
    bt = p.get("$basetexture") or p.get("$normalmap")
    if not bt or tex_path(bt) not in fs:
        return None, sh, p
    t = VTF(fs.read(tex_path(bt)))
    im = t.image(maxdim)
    if im.dtype != np.uint8:
        im = np.clip(im ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
    p = dict(p)
    p["_size"] = (t.w, t.h)
    return im, sh, p


def material_sheet(fs, mats, out, cols=8, tile=170):
    errors = []
    rows = math.ceil(len(mats) / cols)
    W, H = cols * tile, rows * (tile + 24)
    img = Image.new("RGB", (W, H), (24, 24, 28))
    dr = ImageDraw.Draw(img)
    for i, m in enumerate(mats):
        x, y = (i % cols) * tile, (i // cols) * (tile + 24)
        try:
            im, sh, p = tex_image(fs, m)
        except ASSET_ERRORS as ex:
            im, sh, p = None, "ERR " + str(ex)[:20], None
        if im is not None:
            t = Image.fromarray(im[..., :3])
            t.thumbnail((tile - 4, tile - 4))
            if max(t.size) < tile - 4:
                s = (tile - 4) / max(t.size)
                t = t.resize((max(1, int(t.size[0] * s)), max(1, int(t.size[1] * s))))
            img.paste(t, (x + 2, y + 2))
        else:
            errors.append((m, sh or "no preview texture"))
        nm = m.replace("materials/", "").replace(".vmt", "")
        sz = f"{p['_size'][0]}x{p['_size'][1]}" if p and "_size" in p else ""
        dr.text((x + 3, y + tile - 1), nm[-29:], fill=(255, 255, 255))
        dr.text((x + 3, y + tile + 10), "{} {}".format(sz, (sh or "MISSING")[:18]), fill=(160, 200, 255))
    img.save(out)
    return errors


VS = """#version 330
uniform mat4 mvp; in vec3 p; in vec3 n; in vec2 uv; out vec3 vn; out vec2 vuv;
void main(){ gl_Position=mvp*vec4(p,1); vn=n; vuv=uv; }"""
FS = """#version 330
uniform sampler2D t; uniform int mode; in vec3 vn; in vec2 vuv; out vec4 o;
void main(){ vec4 c=texture(t,vuv); if(mode==1&&c.a<0.5) discard;
 vec3 n=normalize(vn); float l=0.45+0.55*max(0.0,dot(n,normalize(vec3(0.5,-0.65,0.75))))+0.15*max(0.0,-n.z);
 o=vec4(c.rgb*l*1.25, mode==2?c.a:1.0); }"""


def look(eye, tgt, up=(0, 0, 1)):
    eye, tgt = np.array(eye, float), np.array(tgt, float)
    f = tgt - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def persp(fov, asp, n, f):
    t = 1 / math.tan(math.radians(fov) / 2)
    return np.array([[t / asp, 0, 0, 0], [0, t, 0, 0], [0, 0, (f + n) / (n - f), 2 * f * n / (n - f)], [0, 0, -1, 0]])


class ModelView:
    def __init__(self, fs, tile=230):
        self.fs, self.tile = fs, tile
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.fbo = self.ctx.simple_framebuffer((tile, tile), 4)
        self.cache = {}

    def tex(self, mat):
        if mat not in self.cache:
            im, _, p = tex_image(self.fs, mat, 512) if mat else (None, None, None)
            if im is None:
                im = np.full((4, 4, 4), (255, 0, 255, 255), np.uint8)
                p = {}
            t = self.ctx.texture((im.shape[1], im.shape[0]), 4, im.tobytes())
            t.build_mipmaps()
            t.repeat_x = t.repeat_y = True
            mode = 1 if str(p.get("$alphatest", "0")) == "1" else (2 if str(p.get("$translucent", "0")) == "1" else 0)
            self.cache[mat] = (t, mode)
        return self.cache[mat]

    def render(self, path, skin=0, yaw=35, pitch=20, body=0):
        m = MDL(self.fs, path)
        if not 0 <= skin < m.nskinfam:
            raise ValueError(f"skin {skin} unavailable ({m.nskinfam} variants)")
        P, N, UV, groups = m.mesh(body)
        used = np.unique(np.concatenate([g[1].ravel() for g in groups]))
        mn, mx = P[used].min(0), P[used].max(0)
        c, r = (mn + mx) / 2, np.linalg.norm(mx - mn) / 2 + 1e-3
        a, b = math.radians(yaw), math.radians(pitch)
        d = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)])
        eye = c + d * r * 2.75
        mvp = persp(45, 1, r * 0.05, r * 8) @ look(eye, c)
        self.fbo.use()
        self.fbo.clear(0.30, 0.33, 0.38, 1)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.prog["mvp"].write(mvp.T.astype("f4").tobytes())
        mats = m.material_paths(skin)
        vb = self.ctx.buffer(np.hstack([P, N, UV]).astype("f4").tobytes())
        for ref, tri in groups:
            t, mode = self.tex(mats[ref] if ref < len(mats) else None)
            t.use(0)
            self.prog["mode"].value = mode
            ib = self.ctx.buffer(tri.astype("i4").tobytes())
            va = self.ctx.vertex_array(self.prog, [(vb, "3f 3f 2f", "p", "n", "uv")], ib)
            va.render()
            va.release()
            ib.release()
        vb.release()
        im = Image.frombytes("RGBA", (self.tile, self.tile), self.fbo.read(components=4)).transpose(
            Image.FLIP_TOP_BOTTOM
        )
        return im.convert("RGB"), m, mn, mx


def model_sheet(fs, items, out, cols=6, tile=230, yaw=35):
    errors = []
    mv = ModelView(fs, tile)
    rows = math.ceil(len(items) / cols)
    img = Image.new("RGB", (cols * tile, rows * (tile + 34)), (16, 16, 20))
    dr = ImageDraw.Draw(img)
    for i, it in enumerate(items):
        path, skin = it if isinstance(it, tuple) else (it, 0)
        x, y = (i % cols) * tile, (i // cols) * (tile + 34)
        try:
            im, m, mn, mx = mv.render(path, skin, yaw)
            img.paste(im, (x, y))
            info = (
                f"{'S' if m.staticprop else '-'} sk{skin}/{m.nskinfam} "
                f"x{mn[0]:.0f}..{mx[0]:.0f} y{mn[1]:.0f}..{mx[1]:.0f}"
            )
            info2 = f"z{mn[2]:.0f}..{mx[2]:.0f} phy{int(m.has_phys)}"
        except (*ASSET_ERRORS, moderngl.Error) as ex:
            info, info2 = "ERR " + repr(ex)[:34], ""
            errors.append((path, str(ex)[:120]))
        dr.text(
            (x + 3, y + tile - 1),
            path.replace("models/", "").replace(".mdl", "").replace("props_", "")[-38:],
            fill=(255, 255, 255),
        )
        dr.text((x + 3, y + tile + 10), info, fill=(160, 200, 255))
        dr.text((x + 3, y + tile + 21), info2, fill=(160, 200, 255))
    img.save(out)
    mv.ctx.release()
    return errors
