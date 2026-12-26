"""GPU-accelerated coarse VMF lightmap baker for pre-compile `.py` / `.vmf` web previews.

Computes direct sun (with 3x3 PCF shadow map), 32-direction occluded sky hemisphere
ambient, all uncapped point & spot lights (exact VRAD `10000 / d^2` falloff + shadow
maps), water sun/sky blocking, voxel-occluded 1-bounce radiosity + constant tail,
per-prop/overlay 6-face ambient cubes, and voxel-shell connected components for
detached-room culling.

Outputs the exact same `log2_6_14` PNG lightmap atlas format used by compiled `.bsp`
previews so `ui.html` renders `.py` and `.bsp` scenes through one unified pipeline.
Automatically caches results on disk by VMF content hash and degrades gracefully
when optional `[studio]` (`moderngl`/`numpy`) dependencies are not installed.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any, Sequence

from tf2_forge.maps.vmf import Entity, Vec3, VMFMap

_CACHE_VERSION = "vmf_lm_v3"
_DEFAULT_ALBEDO = (0.28, 0.26, 0.24)


def _png_rgba(w: int, h: int, rgba: bytes) -> bytes:
    """Minimal stdlib RGBA PNG encoder (matches `bsp_scene.py`)."""
    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    stride = w * 4
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        off = y * stride
        raw.extend(rgba[off : off + stride])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=3))
        + _chunk(b"IEND", b"")
    )


def _parse_rgb_bri(raw: str | None) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    parts = raw.strip().split()
    if len(parts) < 3:
        return None
    try:
        r, g, b = float(parts[0]), float(parts[1]), float(parts[2])
        if r < 0 or g < 0 or b < 0:
            return None
        bri = float(parts[3]) if len(parts) >= 4 else 200.0
        if bri <= 0:
            return None
        return r, g, b, bri
    except ValueError:
        return None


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


def _source_angles_to_basis(pitch: float, yaw: float, roll: float) -> tuple[Vec3, Vec3, Vec3]:
    """Return 3x3 rotation matrix columns `(R0, R1, R2)` matching Source `AngleMatrix`."""
    sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    sy, cy = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    sr, cr = math.sin(math.radians(roll)), math.cos(math.radians(roll))
    # Forward (+X), Left (+Y), Up (+Z) columns matching `ui.html:sourceEulerRotate`
    c0 = (cp * cy, cp * sy, -sp)
    c1 = (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp)
    c2 = (cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp)
    return c0, c1, c2


def _extract_uncapped_lights(entities: Sequence[Entity]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract sun + ambient + ALL uncapped point/spot lights in exact VRAD linear units."""
    sun: dict[str, Any] = {
        "dir": (0.45, -0.35, 0.82),
        "color_lin": (0.95, 0.90, 0.80),
        "ambient_lin": (0.14, 0.17, 0.22),
        "has_sun": False,
    }
    lights: list[dict[str, Any]] = []
    for ent in entities:
        cls = ent.classname.lower()
        p = ent.properties
        if cls == "light_environment":
            ang = _parse_vec3(p.get("angles")) or (0.0, 0.0, 0.0)
            try:
                pitch = float(p.get("pitch", str(ang[0])))
            except ValueError:
                pitch = ang[0]
            yaw = ang[1]
            # Vector pointing TOWARD the sun (+Z up when pitch < 0)
            pr, yr = math.radians(pitch), math.radians(yaw)
            sd = (-math.cos(pr) * math.cos(yr), -math.cos(pr) * math.sin(yr), math.sin(pr))
            # Wait: Source pitch=-45 shines DOWN (-Z), so vector TOWARD sun has +Z = -sin(pitch)
            sd = (-math.cos(pr) * math.cos(yr), -math.cos(pr) * math.sin(yr), -math.sin(pr))
            if sd[2] < 0.0:
                sd = (-sd[0], -sd[1], -sd[2])
            ln = math.sqrt(sd[0] ** 2 + sd[1] ** 2 + sd[2] ** 2) or 1.0
            sun["dir"] = (sd[0] / ln, sd[1] / ln, sd[2] / ln)
            sun["has_sun"] = True

            l_hdr = _parse_rgb_bri(p.get("_lightHDR"))
            l_ldr = _parse_rgb_bri(p.get("_light"))
            l_val = l_hdr if l_hdr is not None else l_ldr
            try:
                l_scale = float(p.get("_lightscaleHDR", "1.0")) if l_hdr is not None else 1.0
            except ValueError:
                l_scale = 1.0
            if l_val is not None:
                r, g, b, bri = l_val
                mul = (bri / 255.0) * max(0.0, l_scale)
                sun["color_lin"] = (
                    ((r / 255.0) ** 2.2) * mul,
                    ((g / 255.0) ** 2.2) * mul,
                    ((b / 255.0) ** 2.2) * mul,
                )

            a_hdr = _parse_rgb_bri(p.get("_ambientHDR"))
            a_ldr = _parse_rgb_bri(p.get("_ambient"))
            a_val = a_hdr if a_hdr is not None else a_ldr
            try:
                a_scale = float(p.get("_AmbientScaleHDR", p.get("_ambientscaleHDR", "1.0"))) if a_hdr is not None else 1.0
            except ValueError:
                a_scale = 1.0
            if a_val is not None:
                r, g, b, bri = a_val
                mul = (bri / 255.0) * max(0.0, a_scale)
                sun["ambient_lin"] = (
                    ((r / 255.0) ** 2.2) * mul,
                    ((g / 255.0) ** 2.2) * mul,
                    ((b / 255.0) ** 2.2) * mul,
                )

        elif cls in ("light", "light_spot"):
            org = _parse_vec3(p.get("origin"))
            if org is None:
                continue
            l_hdr = _parse_rgb_bri(p.get("_lightHDR"))
            l_ldr = _parse_rgb_bri(p.get("_light"))
            l_val = l_hdr if l_hdr is not None else l_ldr
            if l_val is None:
                continue
            try:
                l_scale = float(p.get("_lightscaleHDR", "1.0")) if l_hdr is not None else 1.0
            except ValueError:
                l_scale = 1.0
            r, g, b, bri = l_val
            mul = (bri / 255.0) * max(0.0, l_scale)
            col_lin = (
                ((r / 255.0) ** 2.2) * mul,
                ((g / 255.0) ** 2.2) * mul,
                ((b / 255.0) ** 2.2) * mul,
            )
            if max(col_lin) < 1e-4:
                continue
            is_spot = cls == "light_spot"
            sdir = (0.0, 0.0, -1.0)
            inner_cos = -1.0
            outer_cos = -1.0
            outer_deg = 60.0
            if is_spot:
                ang = _parse_vec3(p.get("angles")) or (0.0, 0.0, 0.0)
                try:
                    sp = float(p.get("pitch", str(ang[0])))
                except ValueError:
                    sp = ang[0]
                sy = ang[1]
                sdir = (
                    math.cos(math.radians(sp)) * math.cos(math.radians(sy)),
                    math.cos(math.radians(sp)) * math.sin(math.radians(sy)),
                    math.sin(math.radians(sp)),
                )
                # Source `light_spot` positive pitch points UP in `pitch` key if `-90` means down:
                # In Source Hammer, `pitch = -90` shines straight DOWN (-Z), so sin(-90) = -1.0!
                sl = math.sqrt(sdir[0] ** 2 + sdir[1] ** 2 + sdir[2] ** 2) or 1.0
                sdir = (sdir[0] / sl, sdir[1] / sl, sdir[2] / sl)
                try:
                    ic = max(1.0, min(89.0, float(p.get("_inner_cone", "30"))))
                except ValueError:
                    ic = 30.0
                try:
                    oc = max(ic + 1.0, min(89.5, float(p.get("_cone", "50"))))
                except ValueError:
                    oc = max(ic + 1.0, 50.0)
                inner_cos = math.cos(math.radians(ic))
                outer_cos = math.cos(math.radians(oc))
                outer_deg = oc
            # Honor optional Source attenuation keys (`_constant_attn`, `_linear_attn`, `_quadratic_attn`)
            try:
                c_attn = max(0.0, float(p.get("_constant_attn", "0") or 0))
            except ValueError:
                c_attn = 0.0
            try:
                l_attn = max(0.0, float(p.get("_linear_attn", "0") or 0))
            except ValueError:
                l_attn = 0.0
            try:
                q_attn = max(0.0, float(p.get("_quadratic_attn", "0") or 0))
            except ValueError:
                q_attn = 0.0
            if c_attn == 0.0 and l_attn == 0.0 and q_attn == 0.0:
                q_attn = 1.0
            # Effective range where irradiance drops below ~0.005
            far_r = min(2200.0, max(450.0, math.sqrt(max(col_lin) * 10000.0 / 0.004)))
            lights.append(
                {
                    "origin": org,
                    "color_lin": col_lin,
                    "is_spot": is_spot,
                    "dir": sdir,
                    "inner_cos": inner_cos,
                    "outer_cos": outer_cos,
                    "outer_deg": outer_deg,
                    "far": far_r,
                    "c_attn": c_attn,
                    "l_attn": l_attn,
                    "q_attn": q_attn,
                }
            )
    return sun, lights


def _estimate_material_albedo(textures: dict[str, dict[str, Any]]) -> dict[str, tuple[float, float, float]]:
    """Estimate mean linear albedo per material from decoded PNG data URIs (for bounce radiosity)."""
    out: dict[str, tuple[float, float, float]] = {}
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return out
    for mkey, info in textures.items():
        uri = info.get("data_uri")
        if not uri or "," not in uri:
            continue
        try:
            raw = base64.b64decode(uri.split(",", 1)[1])
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((8, 8), Image.BILINEAR)
            arr = (np.asarray(im, dtype=np.float32) / 255.0) ** 2.2
            m = arr.mean(axis=(0, 1))
            tint = info.get("tint")
            if isinstance(tint, (list, tuple)) and len(tint) >= 3:
                m = m * np.array([max(0.0, float(tint[0])) ** 2.2, max(0.0, float(tint[1])) ** 2.2, max(0.0, float(tint[2])) ** 2.2], dtype=np.float32)
            out[mkey] = (float(min(0.85, m[0])), float(min(0.85, m[1])), float(min(0.85, m[2])))
        except Exception:
            pass
    return out


def _clip_poly(poly: list[Any], n: Any, d: float) -> list[Any]:
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        da, db = float(a @ n) - d, float(b @ n) - d
        if da >= 0.0:
            out.append(a)
        if (da > 0.0 > db) or (da < 0.0 < db):
            out.append(a + (b - a) * (da / (da - db)))
    return out


def parse_texlights(text: str) -> dict[str, tuple[float, float, float]]:
    """Parse Source `lights.rad` texlight table into `{material_lower: linear_rgb}`."""
    out: dict[str, tuple[float, float, float]] = {}
    for ln in text.splitlines():
        parts = ln.split("//", 1)[0].split()
        if len(parts) < 4 or parts[0].lower() == "forcetextureshadow":
            continue
        try:
            v = [float(x) for x in parts[1:9]]
        except ValueError:
            continue
        r, g, b = v[:3]
        bri = v[3] if len(v) > 3 else 255.0
        out[parts[0].replace("\\", "/").lower()] = (
            ((max(0.0, r) / 255.0) ** 2.2) * bri / 255.0,
            ((max(0.0, g) / 255.0) ** 2.2) * bri / 255.0,
            ((max(0.0, b) / 255.0) ** 2.2) * bri / 255.0,
        )
    return out


def _extract_texlights(
    brushes: list[dict[str, Any]],
    textures: dict[str, dict[str, Any]],
    table: dict[str, tuple[float, float, float]],
    chop: float = 64.0,
) -> list[dict[str, Any]]:
    """Subdivide `lights.rad` emissive world faces into <= 64 HU VRAD surface lights."""
    import numpy as np

    out: list[dict[str, Any]] = []
    if not table:
        return out
    for b in brushes:
        if b.get("category") != "world":
            continue
        for f in b.get("faces", []):
            mkey = (f.get("material") or "").replace("\\", "/").strip().lstrip("/").upper()
            col = table.get(mkey.lower())
            if col is None or max(col) <= 0.0:
                continue
            verts = f.get("verts") or []
            if len(verts) < 3:
                continue
            poly0 = [np.asarray(v, dtype=np.float64) for v in verts]
            n = np.asarray(f.get("normal") or [0.0, 0.0, 1.0], dtype=np.float64)
            nl = float(np.linalg.norm(n)) or 1.0
            n = n / nl
            info = textures.get(mkey) or {}
            tw = float(info.get("orig_width") or 64.0)
            th = float(info.get("orig_height") or 64.0)
            su = abs(float(f["uaxis"][4])) if f.get("uaxis") and len(f["uaxis"]) > 4 else 0.25
            sv = abs(float(f["vaxis"][4])) if f.get("vaxis") and len(f["vaxis"]) > 4 else 0.25
            k_tex = 1.0 / (max(su, 1e-3) * max(sv, 1e-3) * max(tw, 1.0) * max(th, 1.0))
            pend, cells = [poly0], []
            while pend:
                q = pend.pop()
                arr = np.stack(q)
                ext = arr.max(0) - arr.min(0)
                ax = int(ext.argmax())
                if float(ext[ax]) <= chop:
                    cells.append(q)
                    continue
                nn = np.zeros(3, dtype=np.float64)
                nn[ax] = 1.0
                mid = float(arr[:, ax].max() + arr[:, ax].min()) * 0.5
                for sg in (1.0, -1.0):
                    c = _clip_poly(q, nn * sg, mid * sg)
                    if len(c) >= 3:
                        pend.append(c)
            for q in cells:
                area = 0.5 * sum(
                    float(np.linalg.norm(np.cross(q[i] - q[0], q[i + 1] - q[0])))
                    for i in range(1, len(q) - 1)
                )
                if area < 1.0:
                    continue
                cl = (col[0] * area * k_tex, col[1] * area * k_tex, col[2] * area * k_tex)
                ctr = np.mean(q, axis=0) + n * 0.5
                out.append(
                    {
                        "origin": (float(ctr[0]), float(ctr[1]), float(ctr[2])),
                        "color_lin": cl,
                        "is_spot": True,
                        "surface": True,
                        "dir": (float(n[0]), float(n[1]), float(n[2])),
                        "inner_cos": 0.0,
                        "outer_cos": 0.0,
                        "outer_deg": 82.0,
                        "far": min(2200.0, max(120.0, math.sqrt(max(cl) * 10000.0 / 0.004))),
                        "c_attn": 0.0,
                        "l_attn": 0.0,
                        "q_attn": 1.0,
                    }
                )
    return out


def _compute_vmf_bake_hash(
    brushes: list[dict[str, Any]],
    bsp_world_verts: list[float],
    sky3d_info: dict[str, Any] | None,
    sky3d_world_verts: list[float],
    sun: dict[str, Any],
    lights: list[dict[str, Any]],
    water_volumes: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    overlays: list[dict[str, Any]],
    textures: dict[str, dict[str, Any]],
    prop_meshes: dict[str, dict[str, Any]],
) -> str:
    import array as _array

    h = hashlib.sha256()
    h.update(_CACHE_VERSION.encode("ascii"))
    h.update(json.dumps(sun, sort_keys=True).encode("utf-8"))
    h.update(json.dumps(lights, sort_keys=True).encode("utf-8"))
    h.update(json.dumps(water_volumes, sort_keys=True).encode("utf-8"))
    h.update(json.dumps(sky3d_info or {}, sort_keys=True).encode("utf-8"))
    for bi, b in enumerate(brushes):
        cat = b.get("category")
        if cat not in ("world", "skybox"):
            continue
        h.update(f"{bi}|{cat}|{bool(b.get('no_cast'))}|{b.get('mins')}|{b.get('maxs')}".encode("ascii"))
        if cat == "world":
            for f in b.get("faces", []):
                h.update(
                    f"{f.get('material')}|{f.get('lightmapscale', 16)}|{f.get('verts')}".encode("utf-8")
                )
    if bsp_world_verts:
        h.update(_array.array("f", bsp_world_verts).tobytes())
    if sky3d_world_verts:
        h.update(_array.array("f", sky3d_world_verts).tobytes())
    for mkey in sorted(textures):
        ti = textures[mkey]
        h.update(
            f"{mkey}|{ti.get('mode', 0)}|{ti.get('alpha_cutout', False)}|{ti.get('alpha_ref', 0.5)}|{ti.get('unlit', False)}|{ti.get('tint')}|{len(ti.get('data_uri') or '')}".encode("utf-8")
        )
    for ei, e in enumerate(entities):
        if e.get("category") in ("prop", "pickup"):
            h.update(f"{ei}|{e.get('classname')}|{e.get('model')}|{e.get('origin')}|{e.get('angles')}|{e.get('scale')}".encode("ascii"))
    for mkey in sorted(prop_meshes):
        pm = prop_meshes[mkey]
        h.update(
            f"{mkey}|{pm.get('vertex_count', 0)}|{pm.get('triangle_count', 0)}|{pm.get('mins')}|{pm.get('maxs')}".encode("utf-8")
        )
    for ov in overlays:
        h.update(f"{ov.get('material')}|{ov.get('verts')}".encode("ascii"))
    return h.hexdigest()[:20]


def bake_vmf_lightmap(
    vmf: VMFMap,
    *,
    brushes: list[dict[str, Any]],
    bsp_world_verts: list[float],
    bsp_world_mats: list[str],
    bsp_world_tri_mats: list[int],
    sky3d_info: dict[str, Any] | None,
    sky3d_world_verts: list[float],
    sky3d_world_tri_mats: list[int],
    sky3d_props: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    prop_meshes: dict[str, dict[str, Any]],
    overlays: list[dict[str, Any]],
    water_volumes: list[dict[str, Any]],
    textures: dict[str, dict[str, Any]],
    texlights: dict[str, tuple[float, float, float]] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Bake a coarse GPU-accelerated lightmap + prop ambient cubes + PVS shells for a VMF scene.

    Mutates `brushes` (adds `f["luvs"]`), `entities` (adds `ambient_cube`, `sun_vis`, `baked_vc_b64`, `comp`),
    `sky3d_props` (adds `ambient_cube`, `sun_vis`), and `overlays` (adds `ambient_cube`, `sun_vis`, `comp`).
    Returns a dict containing `lightmap`, `bsp_world_luvs`, `sky3d_world_luvs`, `pvs_components`,
    and `bsp_world_tri_comps`, or `None` if `numpy`/`moderngl` is unavailable.
    """
    try:
        import moderngl
        import numpy as np
    except ImportError:
        return None

    sun, lights = _extract_uncapped_lights(vmf.entities)
    lights = lights + _extract_texlights(brushes, textures, texlights or {})
    bake_hash = _compute_vmf_bake_hash(
        brushes,
        bsp_world_verts,
        sky3d_info,
        sky3d_world_verts,
        sun,
        lights,
        water_volumes,
        entities,
        overlays,
        textures,
        prop_meshes,
    )
    cache_path = (cache_dir or (Path("build") / "cache" / "vmf_lm")) / f"{bake_hash}.json.gz"
    if cache_path.is_file():
        try:
            cached = json.loads(zlib.decompress(cache_path.read_bytes()).decode("utf-8"))
            if _apply_cached_bake(cached, brushes, entities, sky3d_props, overlays):
                return cached["result"]
        except Exception:
            pass

    def _mat_mode(mkey: str) -> int:
        info = textures.get(mkey)
        return int(info.get("mode", 0)) if info else 0

    def _mat_unlit(mkey: str) -> bool:
        info = textures.get(mkey)
        return bool(info.get("unlit", False)) if info else False

    def _mat_is_occluder(mkey: str) -> bool:
        if not mkey or mkey.startswith("TOOLS/"):
            return False
        info = textures.get(mkey)
        if info:
            if int(info.get("mode", 0)) != 0 or info.get("alpha_cutout"):
                return False
        else:
            ml = mkey.lower()
            if any(tok in ml for tok in ("water", "glass", "window", "grate", "fence", "refract", "truss", "nodraw")):
                return False
        return True

    mat_albedo = _estimate_material_albedo(textures)

    # ------------------------------------------------------------------
    # 1. Collect opaque occluder triangles (world + displacements + static props + scaled 3D skybox)
    # ------------------------------------------------------------------
    occ_tris: list[np.ndarray] = []
    cut_tris: dict[str, list[np.ndarray]] = {}
    sky_occ_tris: list[np.ndarray] = []
    solid_aabbs: list[tuple[float, float, float, float, float, float]] = []

    for b in brushes:
        if b.get("category") != "world" or b.get("no_cast"):
            continue
        b_has_occ = False
        for f in b.get("faces", []):
            mkey = (f.get("material") or "").replace("\\", "/").strip().lstrip("/").upper()
            if not _mat_is_occluder(mkey):
                continue
            vs = f.get("verts") or []
            if len(vs) < 3:
                continue
            b_has_occ = True
            p0 = vs[0]
            tri_pts = []
            for i in range(1, len(vs) - 1):
                tri_pts.append(p0)
                tri_pts.append(vs[i])
                tri_pts.append(vs[i + 1])
            occ_tris.append(np.asarray(tri_pts, dtype=np.float32))
        if b_has_occ and b.get("mins") and b.get("maxs"):
            mn, mx = b["mins"], b["maxs"]
            solid_aabbs.append((float(mn[0]), float(mn[1]), float(mn[2]), float(mx[0]), float(mx[1]), float(mx[2])))

    # Playable displacements as occluders
    n_disp_tris = len(bsp_world_verts) // 27
    if n_disp_tris > 0:
        dv = np.asarray(bsp_world_verts[: n_disp_tris * 27], dtype=np.float32).reshape(n_disp_tris, 3, 9)
        disp_pos = dv[:, :, :3]
        keep_mask = np.array(
            [
                _mat_is_occluder(bsp_world_mats[m_i]) if 0 <= m_i < len(bsp_world_mats) else True
                for m_i in bsp_world_tri_mats[:n_disp_tris]
            ],
            dtype=bool,
        )
        if np.any(keep_mask):
            occ_tris.append(disp_pos[keep_mask].reshape(-1, 3))

    # Static props as occluders (matches VRAD static-prop shadows!)
    for e in entities:
        if (e.get("classname") or "").lower() != "prop_static":
            continue
        mkey = e.get("model")
        mesh = prop_meshes.get(mkey) if mkey else None
        if not mesh or not mesh.get("has_mesh") or not mesh.get("positions") or not mesh.get("indices"):
            continue
        pos_arr = np.asarray(mesh["positions"], dtype=np.float32).reshape(-1, 3)
        idx_arr = np.asarray(mesh["indices"], dtype=np.int32)
        if len(idx_arr) < 3:
            continue
        org = np.asarray(e.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
        ang = e.get("angles") or [0.0, 0.0, 0.0]
        scf = float(e.get("scale") or 1.0)
        c0, c1, c2 = _source_angles_to_basis(float(ang[0]), float(ang[1]), float(ang[2]))
        R = np.array([[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]], dtype=np.float32)
        wpos = (pos_arr * scf) @ R.T + org
        for sm in mesh.get("submeshes") or [{"material": "", "start": 0, "count": len(idx_arr)}]:
            sidx = idx_arr[sm["start"] : sm["start"] + sm["count"]]
            if len(sidx) < 3:
                continue
            sk = (sm.get("material") or "").replace("\\", "/").strip().lstrip("/").upper()
            sinfo = textures.get(sk) or {}
            if sinfo.get("alpha_cutout") or int(sinfo.get("mode", 0)) != 0:
                if (sinfo.get("alpha_cutout") or int(sinfo.get("mode", 0)) == 1) and sinfo.get("data_uri") and mesh.get("uvs"):
                    suv = np.asarray(mesh["uvs"], dtype=np.float32).reshape(-1, 2)
                    cut_tris.setdefault(sk, []).append(np.hstack([wpos[sidx], suv[sidx]]).astype(np.float32))
                continue
            occ_tris.append(wpos[sidx].reshape(-1, 3))

    # Scaled 3D skybox geometry + props cast sun & sky shadows onto playable world (matches VRAD!)
    s3_tris_local = len(sky3d_world_verts) // 27
    if sky3d_info is not None:
        so = np.asarray(sky3d_info.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
        ss = float(sky3d_info.get("scale") or 16.0)
        if s3_tris_local > 0:
            sv = np.asarray(sky3d_world_verts[: s3_tris_local * 27], dtype=np.float32).reshape(s3_tris_local, 3, 9)
            s_pos = sv[:, :, :3].reshape(-1, 3)
            sky_occ_tris.append(s_pos)
            occ_tris.append((s_pos - so) * ss)
        for sp3 in sky3d_props:
            mkey = sp3.get("model")
            mesh = prop_meshes.get(mkey) if mkey else None
            if not mesh or not mesh.get("has_mesh") or not mesh.get("positions") or not mesh.get("indices"):
                continue
            pos_arr = np.asarray(mesh["positions"], dtype=np.float32).reshape(-1, 3)
            idx_arr = np.asarray(mesh["indices"], dtype=np.int32)
            org = np.asarray(sp3.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
            ang = sp3.get("angles") or [0.0, 0.0, 0.0]
            scf = float(sp3.get("scale") or 1.0)
            c0, c1, c2 = _source_angles_to_basis(float(ang[0]), float(ang[1]), float(ang[2]))
            R = np.array([[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]], dtype=np.float32)
            wpos = (pos_arr * scf) @ R.T + org
            tris_l = wpos[idx_arr].reshape(-1, 3)
            sky_occ_tris.append(tris_l)
            occ_tris.append((tris_l - so) * ss)

    if not occ_tris:
        return None
    all_occ = np.concatenate(occ_tris, axis=0).astype(np.float32)

    # Compute playable scene bounds from non-sky world brushes + displacements (exclude remote rooms for sun ortho tightness, wait: include all world brushes so remote room gets shadow maps too!)
    world_pts_min = np.array([1e9, 1e9, 1e9], dtype=np.float32)
    world_pts_max = np.array([-1e9, -1e9, -1e9], dtype=np.float32)
    for b in brushes:
        if b.get("category") == "world" and b.get("mins") and b.get("maxs"):
            world_pts_min = np.minimum(world_pts_min, np.asarray(b["mins"], dtype=np.float32))
            world_pts_max = np.maximum(world_pts_max, np.asarray(b["maxs"], dtype=np.float32))
    if n_disp_tris > 0:
        dp = np.asarray(bsp_world_verts[: n_disp_tris * 27], dtype=np.float32).reshape(-1, 9)[:, :3]
        world_pts_min = np.minimum(world_pts_min, dp.min(axis=0))
        world_pts_max = np.maximum(world_pts_max, dp.max(axis=0))

    # ------------------------------------------------------------------
    # 2. Build luxel patches for world brushes, displacements, and 3D skybox faces
    # ------------------------------------------------------------------
    # Each patch: dict(w, h, pos (N,3), nrm (N,3), albedo (3,), area, kind, ref, local_uvs)
    patches: list[dict[str, Any]] = []
    light_origins = np.asarray([lt["origin"] for lt in lights], dtype=np.float32) if lights else np.zeros((0, 3), dtype=np.float32)

    def _tangent_frame(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(n[2])) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(up, n)
        u /= max(float(np.linalg.norm(u)), 1e-6)
        v = np.cross(n, u)
        v /= max(float(np.linalg.norm(v)), 1e-6)
        return u, v

    # Pre-estimate brush luxel count so large full-size maps stay fast (global cap ~65k brush luxels)
    brush_face_specs: list[tuple[int, int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float, float, float]] = []
    est_brush_luxels = 0
    for b_idx, b in enumerate(brushes):
        if b.get("category") != "world":
            continue
        for f_idx, f in enumerate(b.get("faces", [])):
            mkey = (f.get("material") or "").replace("\\", "/").strip().lstrip("/").upper()
            if not mkey or mkey.startswith("TOOLS/"):
                continue
            mode = _mat_mode(mkey)
            if mode in (3, 4, 5) or _mat_unlit(mkey):
                continue
            vs = f.get("verts") or []
            if len(vs) < 3:
                continue
            pts = np.asarray(vs, dtype=np.float32)
            n = np.asarray(f.get("normal") or [0.0, 0.0, 1.0], dtype=np.float32)
            n /= max(float(np.linalg.norm(n)), 1e-6)
            u_ax, v_ax = _tangent_frame(n)
            us = pts @ u_ax
            vs_c = pts @ v_ax
            d_plane = float(np.mean(pts @ n))
            u0, u1 = float(us.min()), float(us.max())
            v0, v1 = float(vs_c.min()), float(vs_c.max())
            span_u = max(1.0, u1 - u0)
            span_v = max(1.0, v1 - v0)
            base_step = max(4.0, min(16.0, float(f.get("lightmapscale") or 16.0)))
            pw0 = max(2, min(96, int(math.ceil(span_u / base_step)) + 1))
            ph0 = max(2, min(96, int(math.ceil(span_v / base_step)) + 1))
            est_brush_luxels += pw0 * ph0
            brush_face_specs.append((b_idx, f_idx, mkey, n, u_ax, v_ax, us, vs_c, d_plane, u0, u1, v0, v1, span_u, span_v, base_step))

    global_step_mul = math.sqrt(est_brush_luxels / 65000.0) if est_brush_luxels > 65000 else 1.0
    max_dim_patch = 64 if global_step_mul > 1.05 else 96

    for b_idx, f_idx, mkey, n, u_ax, v_ax, us, vs_c, d_plane, u0, u1, v0, v1, span_u, span_v, base_step in brush_face_specs:
        lux_step = base_step * global_step_mul
        pw = max(2, min(max_dim_patch, int(math.ceil(span_u / lux_step)) + 1))
        ph = max(2, min(max_dim_patch, int(math.ceil(span_v / lux_step)) + 1))
        gu = np.linspace(u0, u1, pw, dtype=np.float32)
        gv = np.linspace(v0, v1, ph, dtype=np.float32)
        uu, vv = np.meshgrid(gu, gv)  # (ph, pw)
        p_grid = (
            uu.ravel()[:, None] * u_ax[None, :]
            + vv.ravel()[:, None] * v_ax[None, :]
            + d_plane * n[None, :]
        )
        n_grid = np.repeat(n[None, :], pw * ph, axis=0)
        v_lu = (us - u0) / span_u
        v_lv = (vs_c - v0) / span_v
        patches.append(
            {
                "w": pw,
                "h": ph,
                "pos": p_grid,
                "nrm": n_grid,
                "albedo": mat_albedo.get(mkey, _DEFAULT_ALBEDO),
                "area": span_u * span_v,
                "kind": "brush",
                "ref": (b_idx, f_idx),
                "v_lu": v_lu,
                "v_lv": v_lv,
                "in_sky": False,
            }
        )

    # Displacements (`bsp_world_verts`): bake directly per vertex, packed as strips of width 16!
    disp_vert_slice: tuple[int, int] | None = None
    disp_patch_indices: list[int] = []
    if n_disp_tris > 0:
        dv = np.asarray(bsp_world_verts[: n_disp_tris * 27], dtype=np.float32).reshape(n_disp_tris * 3, 9)
        dpos = dv[:, :3]
        dnrm = dv[:, 3:6]
        dnrm_len = np.maximum(np.linalg.norm(dnrm, axis=1, keepdims=True), 1e-6)
        dnrm = dnrm / dnrm_len
        # Deduplicate displacement grid vertices by rounded position (tolerance 0.2 HU) so each grid node is 1 luxel!
        # Even simpler & bilinear-safe per triangle: group into quad strips or per-displacement 9x9 grids!
        # Wait: `scene.py` emits each displacement as `(gn-1)*(gn-1)*2` consecutive triangles!
        # Let's quantize unique vertices to compute exact smooth lighting at each vertex, then pack per-triangle or per-grid!
        # Actually: if we evaluate smooth lighting per unique vertex `(U, 3)` and pack into a 2D patch of 1x1 texels? No,
        # bilinear filtering would bleed across adjacent unrelated vertices!
        # Instead, reconstruct contiguous `(gn-1)*(gn-1)*2` displacement blocks (or fallback 2x2 per quad)!
        # Let's check: in `scene.py`, each displacement emits `(gn-1)^2` quads, 2 tris per quad, where quad `(r, c)` has:
        #   tri0 = (p00, p01, p11), tri1 = (p00, p11, p10)
        # Every contiguous square grid of `k*k` quads with identical material & shared edges forms a `(k+1) x (k+1)` grid patch!
        ti = 0
        while ti < n_disp_tris:
            # Try to match a power-2 (4x4), power-3 (8x8), or power-4 (16x16) grid emitted by scene.py
            matched_k = 0
            for k in (16, 8, 4):
                need_tris = k * k * 2
                if ti + need_tris <= n_disp_tris:
                    # Verify tri0.v0 == tri1.v0 and tri0.v2 == tri1.v1 for first & last quad
                    ok_g = True
                    m0 = bsp_world_tri_mats[ti]
                    if any(bsp_world_tri_mats[ti + q] != m0 for q in range(need_tris)):
                        ok_g = False
                    else:
                        q = dpos[ti * 3 : (ti + need_tris) * 3].reshape(k, k, 6, 3)
                        ok_g = bool(
                            np.abs(q[:, :-1, 1] - q[:, 1:, 0]).max() < 0.25
                            and np.abs(q[:, :-1, 2] - q[:, 1:, 5]).max() < 0.25
                            and np.abs(q[:-1, :, 5] - q[1:, :, 0]).max() < 0.25
                            and np.abs(q[:-1, :, 2] - q[1:, :, 1]).max() < 0.25
                        )
                    if ok_g:
                        matched_k = k
                        break
            if matched_k > 0:
                k = matched_k
                gn = k + 1
                grid_p = np.zeros((gn, gn, 3), dtype=np.float32)
                grid_n = np.zeros((gn, gn, 3), dtype=np.float32)
                grid_c = np.zeros((gn, gn, 1), dtype=np.float32)
                for r_i in range(k):
                    for c_i in range(k):
                        vb = (ti + (r_i * k + c_i) * 2) * 3
                        # tri0 = (p00, p01, p11), tri1 = (p00, p11, p10)
                        p00, p01, p11 = dpos[vb], dpos[vb + 1], dpos[vb + 2]
                        p10 = dpos[vb + 5]
                        n0, n1 = dnrm[vb], dnrm[vb + 3]
                        grid_p[r_i, c_i] = p00
                        grid_p[r_i, c_i + 1] = p01
                        grid_p[r_i + 1, c_i + 1] = p11
                        grid_p[r_i + 1, c_i] = p10
                        grid_n[r_i, c_i] += n0 + n1
                        grid_n[r_i, c_i + 1] += n0
                        grid_n[r_i + 1, c_i + 1] += n0 + n1
                        grid_n[r_i + 1, c_i] += n1
                        grid_c[r_i, c_i] += 2.0
                        grid_c[r_i, c_i + 1] += 1.0
                        grid_c[r_i + 1, c_i + 1] += 2.0
                        grid_c[r_i + 1, c_i] += 1.0
                grid_n /= np.maximum(np.linalg.norm(grid_n, axis=2, keepdims=True), 1e-6)
                mkey = bsp_world_mats[bsp_world_tri_mats[ti]] if bsp_world_tri_mats[ti] < len(bsp_world_mats) else ""
                area_est = float(np.linalg.norm(grid_p[0, -1] - grid_p[0, 0]) * np.linalg.norm(grid_p[-1, 0] - grid_p[0, 0]))
                patches.append(
                    {
                        "w": gn,
                        "h": gn,
                        "pos": grid_p.reshape(-1, 3),
                        "nrm": grid_n.reshape(-1, 3),
                        "albedo": mat_albedo.get(mkey, _DEFAULT_ALBEDO),
                        "area": max(1.0, area_est),
                        "kind": "disp_grid",
                        "ref": (ti, k),
                        "in_sky": False,
                    }
                )
                ti += k * k * 2
            else:
                # Fallback single triangle -> 2x2 patch
                vb = ti * 3
                p_tri = dpos[vb : vb + 3]
                n_tri = dnrm[vb : vb + 3]
                p_2x2 = np.array([p_tri[0], p_tri[1], p_tri[2], p_tri[2]], dtype=np.float32)
                n_2x2 = np.array([n_tri[0], n_tri[1], n_tri[2], n_tri[2]], dtype=np.float32)
                patches.append(
                    {
                        "w": 2,
                        "h": 2,
                        "pos": p_2x2,
                        "nrm": n_2x2,
                        "albedo": _DEFAULT_ALBEDO,
                        "area": 64.0,
                        "kind": "disp_tri",
                        "ref": ti,
                        "in_sky": False,
                    }
                )
                ti += 1

    # 3D skybox world faces (`sky3d_world_verts`) — bake sun + sky ambient in scaled world coordinates!
    if sky3d_info is not None and s3_tris_local > 0:
        so = np.asarray(sky3d_info.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
        ss = float(sky3d_info.get("scale") or 16.0)
        sv = np.asarray(sky3d_world_verts[: s3_tris_local * 27], dtype=np.float32).reshape(s3_tris_local, 3, 9)
        s_pos = sv[:, :, :3]
        s_nrm = sv[:, :, 3:6]
        # Group consecutive sky3d triangles by normal & plane for fast lightmap UVs (1x1 per face or per tri)
        # Even simpler: pack every sky3d triangle into a 2x2 patch evaluated at its 3 vertices (scaled to world space!)
        for ti in range(s3_tris_local):
            tp_w = (s_pos[ti] - so) * ss
            tn = s_nrm[ti]
            tn_l = np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-6)
            tn = tn / tn_l
            patches.append(
                {
                    "w": 2,
                    "h": 2,
                    "pos": np.array([tp_w[0], tp_w[1], tp_w[2], tp_w[2]], dtype=np.float32),
                    "nrm": np.array([tn[0], tn[1], tn[2], tn[2]], dtype=np.float32),
                    "albedo": _DEFAULT_ALBEDO,
                    "area": 256.0,
                    "kind": "sky3d_tri",
                    "ref": ti,
                    "in_sky": True,
                }
            )

    if not patches:
        return None

    # Bake per-vertex lighting (`baked_vc_b64`) for every `prop_static` so props never self-shadow at their center probe!
    for e_idx, e in enumerate(entities):
        if (e.get("classname") or "").lower() != "prop_static":
            continue
        mesh = prop_meshes.get(e.get("model") or "")
        if not mesh or not mesh.get("has_mesh") or not mesh.get("positions") or not mesh.get("normals"):
            continue
        pa = np.asarray(mesh["positions"], dtype=np.float32).reshape(-1, 3)
        na = np.asarray(mesh["normals"], dtype=np.float32).reshape(-1, 3)
        ang = e.get("angles") or [0.0, 0.0, 0.0]
        c0, c1, c2 = _source_angles_to_basis(float(ang[0]), float(ang[1]), float(ang[2]))
        R = np.array([[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]], dtype=np.float32)
        wn = na @ R.T
        wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-6)
        wp = (pa * float(e.get("scale") or 1.0)) @ R.T + np.asarray(e.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
        patches.append(
            {
                "w": 1,
                "h": len(wp),
                "pos": wp,
                "nrm": wn,
                "albedo": _DEFAULT_ALBEDO,
                "area": 0.0,
                "kind": "prop_vc",
                "ref": e_idx,
                "in_sky": False,
            }
        )

    # Concatenate all luxels into a single contiguous array for vectorized GPU shadow evaluation
    patch_offsets: list[tuple[int, int]] = []
    pos_list = []
    nrm_list = []
    sky_mask_list = []
    cur = 0
    for pt in patches:
        cnt = len(pt["pos"])
        patch_offsets.append((cur, cur + cnt))
        pos_list.append(pt["pos"])
        nrm_list.append(pt["nrm"])
        sky_mask_list.append(np.full(cnt, bool(pt["in_sky"]), dtype=bool))
        cur += cnt

    # Also append prop & overlay probe points (each probe has 1 point evaluated for 6 cube directions!)
    prop_probes: list[tuple[str, int, np.ndarray, bool]] = []
    for e_idx, e in enumerate(entities):
        if e.get("category") in ("prop", "pickup"):
            org = e.get("origin") or [0.0, 0.0, 0.0]
            mkey = e.get("model")
            mesh = prop_meshes.get(mkey) if mkey else None
            dz = 24.0
            if mesh and mesh.get("mins") and mesh.get("maxs"):
                scf = float(e.get("scale") or 1.0)
                dz = max(8.0, 0.5 * (float(mesh["mins"][2]) + float(mesh["maxs"][2])) * scf)
            prop_probes.append(("ent", e_idx, np.array([org[0], org[1], org[2] + dz], dtype=np.float32), False))
    for o_idx, ov in enumerate(overlays):
        vs = ov.get("verts") or []
        if len(vs) >= 4:
            ctr = np.mean(np.asarray(vs, dtype=np.float32), axis=0)
            on = np.asarray(ov.get("normal") or [0.0, 0.0, 1.0], dtype=np.float32)
            on /= max(float(np.linalg.norm(on)), 1e-6)
            pt_ov = ctr + on * 6.0
            in_sk = bool(ov.get("in_sky3d"))
            if in_sk and sky3d_info is not None:
                so = np.asarray(sky3d_info.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
                ss = float(sky3d_info.get("scale") or 16.0)
                pt_ov = (pt_ov - so) * ss
            prop_probes.append(("ov", o_idx, pt_ov, in_sk))
    if sky3d_info is not None:
        so = np.asarray(sky3d_info.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
        ss = float(sky3d_info.get("scale") or 16.0)
        for sp_idx, sp3 in enumerate(sky3d_props):
            org = np.asarray(sp3.get("origin") or [0.0, 0.0, 0.0], dtype=np.float32)
            pt_w = (org + np.array([0.0, 0.0, 24.0], dtype=np.float32) - so) * ss
            prop_probes.append(("sky3d_prop", sp_idx, pt_w, True))

    n_lux = cur
    lux_pos = np.concatenate(pos_list, axis=0).astype(np.float32)
    lux_nrm = np.concatenate(nrm_list, axis=0).astype(np.float32)
    lux_in_sky = np.concatenate(sky_mask_list, axis=0)
    lux_bias_pos = lux_pos + lux_nrm * 2.5
    lux_du = np.zeros_like(lux_pos)
    lux_dv = np.zeros_like(lux_pos)

    probe_pos = (
        np.stack([pr[2] for pr in prop_probes], axis=0).astype(np.float32)
        if prop_probes
        else np.zeros((0, 3), dtype=np.float32)
    )
    probe_in_sky = np.array([pr[3] for pr in prop_probes], dtype=bool)
    n_probes = len(prop_probes)

    # Underwater mask: VRAD blocks sun & sky for every luxel/probe inside water volume below surface_z
    def _water_mask(pts: np.ndarray, skip_sky: np.ndarray) -> np.ndarray:
        mask = np.zeros(len(pts), dtype=bool)
        for wv in water_volumes:
            mn = wv.get("mins") or [0, 0, 0]
            mx = wv.get("maxs") or [0, 0, 0]
            sz = float(wv.get("surface_z", mx[2]))
            inside = (
                (~skip_sky)
                & (pts[:, 0] >= mn[0] - 2.0) & (pts[:, 0] <= mx[0] + 2.0)
                & (pts[:, 1] >= mn[1] - 2.0) & (pts[:, 1] <= mx[1] + 2.0)
                & (pts[:, 2] >= mn[2] - 8.0) & (pts[:, 2] < sz - 0.5)
            )
            mask |= inside
        return mask

    lux_underwater = _water_mask(lux_pos, lux_in_sky)
    probe_underwater = _water_mask(probe_pos, probe_in_sky) if n_probes > 0 else np.zeros(0, dtype=bool)

    # ------------------------------------------------------------------
    # 3. GPU Shadow Map Baking via `moderngl`
    # ------------------------------------------------------------------
    ctx = moderngl.create_standalone_context(require=330)
    try:
        depth_prog = ctx.program(
            vertex_shader="""#version 330
            in vec3 p;
            uniform mat4 mvp;
            void main() { gl_Position = mvp * vec4(p, 1.0); }
            """,
            fragment_shader="""#version 330
            out vec4 o;
            void main() { o = vec4(1.0); }
            """,
        )
        vbo = ctx.buffer(all_occ.tobytes())
        vao = ctx.vertex_array(depth_prog, [(vbo, "3f", "p")])
        cut_prog = ctx.program(
            vertex_shader="""#version 330
            in vec3 p; in vec2 t; uniform mat4 mvp; out vec2 uv;
            void main() { uv = t; gl_Position = mvp * vec4(p, 1.0); }""",
            fragment_shader="""#version 330
            in vec2 uv; uniform sampler2D tex; uniform float ref; out vec4 o;
            void main() { if (texture(tex, uv).a < ref) discard; o = vec4(1.0); }""",
        )
        cut_draws: list[tuple[Any, float, Any, Any]] = []
        for ck, arrs in cut_tris.items():
            try:
                from PIL import Image

                ti_c = textures[ck]
                im_c = Image.open(io.BytesIO(base64.b64decode(ti_c["data_uri"].split(",", 1)[1]))).convert("RGBA")
                tx = ctx.texture(im_c.size, 4, im_c.tobytes())
                tx.filter = (moderngl.LINEAR, moderngl.LINEAR)
                cb = ctx.buffer(np.concatenate(arrs).tobytes())
                cv = ctx.vertex_array(cut_prog, [(cb, "3f 2f", "p", "t")])
                cut_draws.append((tx, float(ti_c.get("alpha_ref", 0.5)), cv, cb))
            except Exception:
                pass
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)

        # Helper: build ortho matrix looking along `fwd` covering `all_occ` bounds (tighter XY around world_pts + sky shadows)
        occ_min = all_occ.min(axis=0)
        occ_max = all_occ.max(axis=0)
        # 8 corners of world playable box (for XY framing) and full occ box (for Z near/far so 3D skybox occluders aren't clipped!)
        w_corners = np.array(
            [[world_pts_min[0] if ix == 0 else world_pts_max[0],
              world_pts_min[1] if iy == 0 else world_pts_max[1],
              world_pts_min[2] if iz == 0 else world_pts_max[2]]
             for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)],
            dtype=np.float32,
        )
        o_corners = np.array(
            [[occ_min[0] if ix == 0 else occ_max[0],
              occ_min[1] if iy == 0 else occ_max[1],
              occ_min[2] if iz == 0 else occ_max[2]]
             for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)],
            dtype=np.float32,
        )

        def _make_ortho(light_dir_to_sky: np.ndarray, *, cover_all: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            fwd = -light_dir_to_sky / max(float(np.linalg.norm(light_dir_to_sky)), 1e-6)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(fwd[2])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            right = np.cross(fwd, up)
            right /= max(float(np.linalg.norm(right)), 1e-6)
            u_vec = np.cross(right, fwd)
            u_vec /= max(float(np.linalg.norm(u_vec)), 1e-6)

            xy_c = o_corners if cover_all else w_corners
            rx = xy_c @ right
            ry = xy_c @ u_vec
            rz = o_corners @ fwd
            rmin, rmax = float(rx.min()) - 64.0, float(rx.max()) + 64.0
            umin, umax = float(ry.min()) - 64.0, float(ry.max()) + 64.0
            fmin, fmax = float(rz.min()) - 64.0, float(rz.max()) + 64.0

            sx = 2.0 / max(1.0, rmax - rmin)
            sy = 2.0 / max(1.0, umax - umin)
            sz = 2.0 / max(1.0, fmax - fmin)
            M = np.eye(4, dtype=np.float32)
            M[0, :3] = right * sx
            M[0, 3] = -(rmax + rmin) * 0.5 * sx
            M[1, :3] = u_vec * sy
            M[1, 3] = -(umax + umin) * 0.5 * sy
            M[2, :3] = fwd * sz
            M[2, 3] = -(fmax + fmin) * 0.5 * sz
            return M, right, u_vec, fwd, np.array([rmin, umin, fmin], dtype=np.float32), np.array([rmax, umax, fmax], dtype=np.float32)

        def _render_depth(fbo: Any, dtex: Any, M: np.ndarray, size: int) -> np.ndarray:
            fbo.use()
            ctx.viewport = (0, 0, size, size)
            fbo.clear(depth=1.0)
            depth_prog["mvp"].write(M.T.astype("f4").tobytes())
            vao.render()
            if cut_draws:
                cut_prog["mvp"].write(M.T.astype("f4").tobytes())
                for tx, rf, cv, _cb in cut_draws:
                    tx.use(0)
                    cut_prog["ref"].value = rf
                    cv.render()
            return np.frombuffer(dtex.read(), dtype=np.float32).reshape(size, size)

        def _eval_ortho_vis(
            depth_map: np.ndarray,
            pts: np.ndarray,
            right: np.ndarray,
            u_vec: np.ndarray,
            fwd: np.ndarray,
            bmin: np.ndarray,
            bmax: np.ndarray,
            *,
            pcf: bool = False,
            bias: float = 0.0007,
        ) -> np.ndarray:
            sz = depth_map.shape[0]
            inv_span = 1.0 / np.maximum(bmax - bmin, 1.0)
            ux = ((pts @ right) - bmin[0]) * inv_span[0]
            vy = ((pts @ u_vec) - bmin[1]) * inv_span[1]
            zf = ((pts @ fwd) - bmin[2]) * inv_span[2]
            in_b = (ux >= 0.0) & (ux <= 1.0) & (vy >= 0.0) & (vy <= 1.0) & (zf >= 0.0) & (zf <= 1.0)
            if not pcf:
                ix = np.clip((ux * sz).astype(np.int32), 0, sz - 1)
                iy = np.clip((vy * sz).astype(np.int32), 0, sz - 1)
                d_s = depth_map[iy, ix]
                vis = np.where(in_b, (zf - bias <= d_s).astype(np.float32), 1.0)
                return vis
            # 3x3 PCF supersampling for clean sun-shadow edges!
            fx = ux * sz - 0.5
            fy = vy * sz - 0.5
            cx = np.rint(fx).astype(np.int32)
            cy = np.rint(fy).astype(np.int32)
            acc = np.zeros(len(pts), dtype=np.float32)
            for dx in (-1, 0, 1):
                ix = np.clip(cx + dx, 0, sz - 1)
                for dy in (-1, 0, 1):
                    iy = np.clip(cy + dy, 0, sz - 1)
                    acc += (zf - bias <= depth_map[iy, ix]).astype(np.float32)
            return np.where(in_b, acc * (1.0 / 9.0), 1.0)

        # ---- A. Sun Shadow Map (2048x2048 with 3x3 PCF) ----
        sun_dir = np.asarray(sun["dir"], dtype=np.float32)
        sun_col = np.asarray(sun["color_lin"], dtype=np.float32)
        amb_col = np.asarray(sun["ambient_lin"], dtype=np.float32)

        sun_sz = 2048
        sun_dtex = ctx.depth_texture((sun_sz, sun_sz))
        sun_fbo = ctx.framebuffer(depth_attachment=sun_dtex)
        M_sun, s_r, s_u, s_f, s_mn, s_mx = _make_ortho(sun_dir, cover_all=False)
        sun_depth = _render_depth(sun_fbo, sun_dtex, M_sun, sun_sz)

        # Also a full-world+sky3d sun shadow map if 3D skybox exists (for sky3d faces/props!)
        lux_sun_vis = _eval_ortho_vis(sun_depth, lux_bias_pos, s_r, s_u, s_f, s_mn, s_mx, pcf=True, bias=0.0009)
        if np.any(lux_in_sky):
            M_ss, sr2, su2, sf2, smn2, smx2 = _make_ortho(sun_dir, cover_all=True)
            sd2 = _render_depth(sun_fbo, sun_dtex, M_ss, sun_sz)
            lux_sun_vis[lux_in_sky] = _eval_ortho_vis(sd2, lux_bias_pos[lux_in_sky], sr2, su2, sf2, smn2, smx2, pcf=False, bias=0.0015)
        for pt, (s0, s1) in zip(patches, patch_offsets):
            if pt["kind"] == "brush":
                g = pt["pos"].reshape(pt["h"], pt["w"], 3)
                lux_du[s0:s1] = (g[0, 1] - g[0, 0]) * (1.0 / 3.0)
                lux_dv[s0:s1] = (g[1, 0] - g[0, 0]) * (1.0 / 3.0)
        br_m = np.any(lux_du != 0.0, axis=1)
        if np.any(br_m):
            acc_v = np.zeros(int(br_m.sum()), dtype=np.float32)
            bp_br = lux_bias_pos[br_m]
            du_br = lux_du[br_m]
            dv_br = lux_dv[br_m]
            for iu in (-1, 0, 1):
                for iv in (-1, 0, 1):
                    acc_v += _eval_ortho_vis(sun_depth, bp_br + du_br * iu + dv_br * iv, s_r, s_u, s_f, s_mn, s_mx, pcf=True, bias=0.0009)
            lux_sun_vis[br_m] = acc_v * (1.0 / 9.0)
        lux_sun_vis[lux_underwater] = 0.0

        probe_sun_vis = (
            _eval_ortho_vis(sun_depth, probe_pos, s_r, s_u, s_f, s_mn, s_mx, pcf=True, bias=0.0012)
            if n_probes > 0
            else np.zeros(0, dtype=np.float32)
        )
        if n_probes > 0:
            if np.any(probe_in_sky):
                probe_sun_vis[probe_in_sky] = 1.0
            probe_sun_vis[probe_underwater] = 0.0

        sun_fbo.release()
        sun_dtex.release()

        ndl_sun = np.maximum(lux_nrm @ sun_dir, 0.0)
        E_dir = (ndl_sun * lux_sun_vis)[:, None] * sun_col[None, :]

        # ---- B. Occluded Sky Hemisphere Ambient (32 Fibonacci upper-hemisphere directions) ----
        K_SKY = 32
        sky_sz = 384
        sky_dtex = ctx.depth_texture((sky_sz, sky_sz))
        sky_fbo = ctx.framebuffer(depth_attachment=sky_dtex)
        golden = math.pi * (3.0 - math.sqrt(5.0))
        sky_vis_lux = np.zeros(n_lux, dtype=np.float32)
        probe_cubes = np.zeros((n_probes, 6, 3), dtype=np.float32)
        cube_axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32)
        probe_sky_vis_axes = np.zeros((n_probes, 6), dtype=np.float32)

        for k in range(K_SKY):
            z_k = 0.06 + (k + 0.5) / K_SKY * 0.92
            rad_k = math.sqrt(max(0.0, 1.0 - z_k * z_k))
            phi_k = golden * k
            d_k = np.array([rad_k * math.cos(phi_k), rad_k * math.sin(phi_k), z_k], dtype=np.float32)
            M_k, kr, ku, kf, kmn, kmx = _make_ortho(d_k, cover_all=False)
            dmap_k = _render_depth(sky_fbo, sky_dtex, M_k, sky_sz)
            vis_k = _eval_ortho_vis(dmap_k, lux_bias_pos, kr, ku, kf, kmn, kmx, pcf=False, bias=0.002)
            # Cosine-weighted upper-hemisphere integral: (2/K) * sum(V_k * max(N·d_k, 0))
            nd_k = np.maximum(lux_nrm @ d_k, 0.0)
            sky_vis_lux += vis_k * nd_k
            if n_probes > 0:
                pvis_k = _eval_ortho_vis(dmap_k, probe_pos, kr, ku, kf, kmn, kmx, pcf=False, bias=0.003)
                pvis_k[probe_in_sky] = 1.0
                pvis_k[probe_underwater] = 0.0
                ax_nd = np.maximum(cube_axes @ d_k, 0.0)  # (6,)
                probe_sky_vis_axes += pvis_k[:, None] * ax_nd[None, :]

        sky_fbo.release()
        sky_dtex.release()

        sky_vis_lux *= 2.0 / K_SKY
        sky_vis_lux[lux_in_sky] = np.maximum(lux_nrm[lux_in_sky, 2] * 0.5 + 0.5, 0.25)
        sky_vis_lux[lux_underwater] = 0.0
        E_dir += sky_vis_lux[:, None] * amb_col[None, :]

        if n_probes > 0:
            probe_sky_vis_axes *= 2.0 / K_SKY
            probe_cubes += probe_sky_vis_axes[:, :, None] * amb_col[None, None, :]

        # ---- C. ALL Uncapped Point & Spot Lights with Shadow Maps (exact VRAD 10000 / d^2) ----
        def _make_persp(org: np.ndarray, fwd: np.ndarray, fov_deg: float, near: float, far: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
            f = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(f[2])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            r = np.cross(f, up)
            r /= max(float(np.linalg.norm(r)), 1e-6)
            u = np.cross(r, f)
            u /= max(float(np.linalg.norm(u)), 1e-6)
            t = math.tan(math.radians(fov_deg) * 0.5)
            # View matrix maps world P -> (dot(P-org, r), dot(P-org, u), -dot(P-org, f))
            V = np.eye(4, dtype=np.float32)
            V[0, :3] = r
            V[0, 3] = -float(org @ r)
            V[1, :3] = u
            V[1, 3] = -float(org @ u)
            V[2, :3] = -f
            V[2, 3] = float(org @ f)
            P = np.zeros((4, 4), dtype=np.float32)
            P[0, 0] = 1.0 / t
            P[1, 1] = 1.0 / t
            P[2, 2] = -(far + near) / (far - near)
            P[2, 3] = -(2.0 * far * near) / (far - near)
            P[3, 2] = -1.0
            return (P @ V).astype(np.float32), r, u, f, t

        def _eval_persp_vis(
            dmap: np.ndarray,
            pts: np.ndarray,
            org: np.ndarray,
            r: np.ndarray,
            u: np.ndarray,
            f: np.ndarray,
            tan_half: float,
            near: float,
            far: float,
            bias_hu: float = 6.0,
        ) -> np.ndarray:
            sz = dmap.shape[0]
            rel = pts - org[None, :]
            vz = rel @ f
            valid = (vz > near) & (vz < far)
            vx = rel @ r
            vy = rel @ u
            inv_vt = 1.0 / np.maximum(vz * tan_half, 1e-4)
            ux = 0.5 * (vx * inv_vt) + 0.5
            vy_uv = 0.5 * (vy * inv_vt) + 0.5
            in_b = valid & (ux >= 0.0) & (ux <= 1.0) & (vy_uv >= 0.0) & (vy_uv <= 1.0)
            ux_c = np.where(in_b, ux, 0.0)
            vy_c = np.where(in_b, vy_uv, 0.0)
            ix = np.clip((ux_c * sz).astype(np.int32), 0, sz - 1)
            iy = np.clip((vy_c * sz).astype(np.int32), 0, sz - 1)
            d_s = dmap[iy, ix]
            # Convert depth buffer back to linear view-space Z for constant-HU bias!
            ndc_z = d_s * 2.0 - 1.0
            z_occ = (2.0 * far * near) / np.maximum((far + near) - ndc_z * (far - near), 1e-4)
            return np.where(in_b, (vz - bias_hu <= z_occ).astype(np.float32), 0.0)

        spot_sz = 256
        spot_dtex = ctx.depth_texture((spot_sz, spot_sz))
        spot_fbo = ctx.framebuffer(depth_attachment=spot_dtex)
        cube_sz = 192
        cube_dtex = ctx.depth_texture((cube_sz, cube_sz))
        cube_fbo = ctx.framebuffer(depth_attachment=cube_dtex)
        cube_dirs = [
            np.array([1, 0, 0], np.float32), np.array([-1, 0, 0], np.float32),
            np.array([0, 1, 0], np.float32), np.array([0, -1, 0], np.float32),
            np.array([0, 0, 1], np.float32), np.array([0, 0, -1], np.float32),
        ]

        for lt in lights:
            lorg = np.asarray(lt["origin"], dtype=np.float32)
            lcol = np.asarray(lt["color_lin"], dtype=np.float32)
            lfar = float(lt["far"])
            is_surf = bool(lt.get("surface"))
            near = 0.4 if is_surf else 4.0
            c_a = float(lt.get("c_attn", 0.0))
            l_a = float(lt.get("l_attn", 0.0))
            q_a = float(lt.get("q_attn", 1.0))

            # Shade from true surface point `lux_pos`, use `lux_bias_pos` only for shadow map lookup
            vec = lorg[None, :] - lux_pos
            d2 = np.sum(vec * vec, axis=1)
            in_rng = (~lux_in_sky) & (d2 < lfar * lfar) & (d2 > 1.0)
            idx_l = np.nonzero(in_rng)[0]
            p_sub = lux_bias_pos[idx_l]
            n_sub = lux_nrm[idx_l]
            v_sub = vec[idx_l]
            dist = np.sqrt(d2[idx_l])
            ldir = v_sub / dist[:, None]
            ndl = np.maximum(np.sum(n_sub * ldir, axis=1), 0.0)
            active = ndl > 1e-4
            idx_l = idx_l[active]
            p_sub = p_sub[active]
            ldir = ldir[active]
            dist = dist[active]
            ndl = ndl[active]
            d2_sub = dist * dist

            # Probes in range
            p_idx = np.zeros(0, dtype=np.int32)
            if n_probes > 0:
                pv = lorg[None, :] - probe_pos
                pd2 = np.sum(pv * pv, axis=1)
                p_idx = np.nonzero((~probe_in_sky) & (pd2 < lfar * lfar) & (pd2 > 1.0))[0]

            if len(idx_l) == 0 and len(p_idx) == 0:
                continue

            if lt["is_spot"]:
                sdir = np.asarray(lt["dir"], dtype=np.float32)
                ic, oc = float(lt["inner_cos"]), float(lt["outer_cos"])
                fov_deg = min(168.0, max(20.0, float(lt["outer_deg"]) * 2.0 + 4.0))
                M_sp, sr, su, sf, st = _make_persp(lorg, sdir, fov_deg, near, lfar)
                dmap_sp = _render_depth(spot_fbo, spot_dtex, M_sp, spot_sz)

                if len(idx_l) > 0:
                    ca = -(ldir @ sdir)
                    t_c = np.clip((ca - oc) / max(1e-4, ic - oc), 0.0, 1.0)
                    spot_w = np.maximum(ca, 0.0) if is_surf else (t_c * np.maximum(ca, 0.0))
                    vis = _eval_persp_vis(dmap_sp, p_sub, lorg, sr, su, sf, st, near, lfar, bias_hu=6.0)
                    if is_surf:
                        denom = d2_sub + 32.0
                    else:
                        denom = np.maximum(c_a * 10000.0 + l_a * 100.0 * dist + q_a * d2_sub, 64.0)
                    atten = (10000.0 / denom) * ndl * spot_w * vis
                    E_dir[idx_l] += atten[:, None] * lcol[None, :]

                if len(p_idx) > 0:
                    pp = probe_pos[p_idx]
                    pv = lorg[None, :] - pp
                    pd = np.sqrt(np.sum(pv * pv, axis=1))
                    pld = pv / pd[:, None]
                    ca = -(pld @ sdir)
                    t_c = np.clip((ca - oc) / max(1e-4, ic - oc), 0.0, 1.0)
                    spot_w = np.maximum(ca, 0.0) if is_surf else (t_c * np.maximum(ca, 0.0))
                    pvis = _eval_persp_vis(dmap_sp, pp, lorg, sr, su, sf, st, near, lfar, bias_hu=10.0)
                    pdenom = np.maximum(c_a * 10000.0 + l_a * 100.0 * pd + q_a * pd * pd, 100.0)
                    atten = np.minimum(4.0, 10000.0 / pdenom) * spot_w * pvis
                    ax_w = np.maximum(pld @ cube_axes.T, 0.0)  # (P, 6)
                    probe_cubes[p_idx] += (atten[:, None] * ax_w)[:, :, None] * lcol[None, None, :]
            else:
                # Omni point light: 6 cube shadow faces
                vis_l = np.zeros(len(idx_l), dtype=np.float32)
                vis_p = np.zeros(len(p_idx), dtype=np.float32)
                pp = probe_pos[p_idx] if len(p_idx) > 0 else np.zeros((0, 3), dtype=np.float32)
                for fdir in cube_dirs:
                    M_c, cr, cu, cf, ct = _make_persp(lorg, fdir, 94.0, near, lfar)
                    dmap_c = _render_depth(cube_fbo, cube_dtex, M_c, cube_sz)
                    if len(idx_l) > 0:
                        vis_l = np.maximum(vis_l, _eval_persp_vis(dmap_c, p_sub, lorg, cr, cu, cf, ct, near, lfar, bias_hu=6.0))
                    if len(p_idx) > 0:
                        vis_p = np.maximum(vis_p, _eval_persp_vis(dmap_c, pp, lorg, cr, cu, cf, ct, near, lfar, bias_hu=10.0))
                if len(idx_l) > 0:
                    denom = np.maximum(c_a * 10000.0 + l_a * 100.0 * dist + q_a * d2_sub, 64.0)
                    atten = (10000.0 / denom) * ndl * vis_l
                    E_dir[idx_l] += atten[:, None] * lcol[None, :]
                if len(p_idx) > 0:
                    pv = lorg[None, :] - pp
                    pd = np.sqrt(np.sum(pv * pv, axis=1))
                    pld = pv / pd[:, None]
                    pdenom = np.maximum(c_a * 10000.0 + l_a * 100.0 * pd + q_a * pd * pd, 100.0)
                    atten = np.minimum(4.0, 10000.0 / pdenom) * vis_p
                    ax_w = np.maximum(pld @ cube_axes.T, 0.0)
                    probe_cubes[p_idx] += (atten[:, None] * ax_w)[:, :, None] * lcol[None, None, :]

        spot_fbo.release()
        spot_dtex.release()
        cube_fbo.release()
        cube_dtex.release()
        for tx, _rf, cv, cb in cut_draws:
            cv.release()
            cb.release()
            tx.release()
        cut_prog.release()
        vao.release()
        vbo.release()
        depth_prog.release()
    finally:
        ctx.release()

    # ------------------------------------------------------------------
    # 4. Coarse 32-HU Solid Voxel Grid -> Occluded 1-Bounce Radiosity + Detached-Room Shells
    # ------------------------------------------------------------------
    vox_step = 32.0
    v_min = world_pts_min - 32.0
    v_max = world_pts_max + 32.0
    dims = np.clip(np.ceil((v_max - v_min) / vox_step).astype(np.int32), 2, 256)
    # Recompute exact voxel size if world exceeds 256*32 = 8192 HU
    vox_size = (v_max - v_min) / dims.astype(np.float32)
    solid_grid = np.zeros((int(dims[0]), int(dims[1]), int(dims[2])), dtype=bool)
    for x0, y0, z0, x1, y1, z1 in solid_aabbs:
        # Shrink slightly by 2 HU so adjacent rooms sharing a wall don't swallow surface probes,
        # while thick walls (>= 16 HU) stay solid!
        ix0 = max(0, int(math.floor((x0 + 2.0 - float(v_min[0])) / float(vox_size[0]))))
        iy0 = max(0, int(math.floor((y0 + 2.0 - float(v_min[1])) / float(vox_size[1]))))
        iz0 = max(0, int(math.floor((z0 + 2.0 - float(v_min[2])) / float(vox_size[2]))))
        ix1 = min(int(dims[0]), int(math.ceil((x1 - 2.0 - float(v_min[0])) / float(vox_size[0]))))
        iy1 = min(int(dims[1]), int(math.ceil((y1 - 2.0 - float(v_min[1])) / float(vox_size[1]))))
        iz1 = min(int(dims[2]), int(math.ceil((z1 - 2.0 - float(v_min[2])) / float(vox_size[2]))))
        if ix1 > ix0 and iy1 > iy0 and iz1 > iz0:
            solid_grid[ix0:ix1, iy0:iy1, iz0:iz1] = True

    def _vox_vis_batch(p_from: np.ndarray, p_to: np.ndarray) -> np.ndarray:
        """Vectorized 8-step midpoint occlusion check on `solid_grid` between `(N, 3)` pairs."""
        # p_from: (N, 3), p_to: (N, 3) -> returns (N,) float32 in {0, 1}
        n_pairs = len(p_from)
        if n_pairs == 0:
            return np.zeros(0, dtype=np.float32)
        ts = np.linspace(0.15, 0.85, 8, dtype=np.float32)[None, :, None]  # (1, 8, 1)
        pts = p_from[:, None, :] * (1.0 - ts) + p_to[:, None, :] * ts  # (N, 8, 3)
        idx = np.floor((pts - v_min[None, None, :]) / vox_size[None, None, :]).astype(np.int32)
        in_g = (
            (idx[..., 0] >= 0) & (idx[..., 0] < dims[0])
            & (idx[..., 1] >= 0) & (idx[..., 1] < dims[1])
            & (idx[..., 2] >= 0) & (idx[..., 2] < dims[2])
        )
        cx = np.clip(idx[..., 0], 0, dims[0] - 1)
        cy = np.clip(idx[..., 1], 0, dims[1] - 1)
        cz = np.clip(idx[..., 2], 0, dims[2] - 1)
        hit = in_g & solid_grid[cx, cy, cz]
        return (~np.any(hit, axis=1)).astype(np.float32)

    # Collect bounce emitters from direct-lit playable patches
    emit_pos: list[np.ndarray] = []
    emit_nrm: list[np.ndarray] = []
    emit_flux: list[np.ndarray] = []
    emit_area: list[float] = []
    for pt, (s0, s1) in zip(patches, patch_offsets):
        if pt["in_sky"] or pt["kind"] == "prop_vc":
            continue
        alb = np.asarray(pt["albedo"], dtype=np.float32)
        gh, gw = pt["h"], pt["w"]
        Eg = E_dir[s0:s1].reshape(gh, gw, 3)
        Pg = pt["pos"].reshape(gh, gw, 3)
        Ng = pt["nrm"].reshape(gh, gw, 3)
        cell = max(4, int(round(160.0 / max(float(np.sqrt(pt["area"] / max(1, gh * gw))), 1.0))))
        for r0 in range(0, gh, cell):
            for c0_ in range(0, gw, cell):
                sl_ = (slice(r0, r0 + cell), slice(c0_, c0_ + cell))
                e_ = Eg[sl_].reshape(-1, 3)
                area = float(pt["area"]) * len(e_) / max(1, gh * gw)
                flux = e_.mean(axis=0) * alb * area
                if float(flux.max()) < 2.0:
                    continue
                nn = Ng[sl_].reshape(-1, 3).mean(axis=0)
                nn /= max(float(np.linalg.norm(nn)), 1e-6)
                emit_pos.append(Pg[sl_].reshape(-1, 3).mean(axis=0))
                emit_nrm.append(nn)
                emit_flux.append(flux)
                emit_area.append(area)

    E_total = E_dir.copy()
    if emit_pos:
        # Keep top 220 strongest bounce emitters
        order = sorted(range(len(emit_flux)), key=lambda i: float(emit_flux[i].max()), reverse=True)[:220]
        ep = np.stack([emit_pos[i] for i in order], axis=0).astype(np.float32)
        en = np.stack([emit_nrm[i] for i in order], axis=0).astype(np.float32)
        ef = np.stack([emit_flux[i] for i in order], axis=0).astype(np.float32)
        ea = np.array([emit_area[i] for i in order], dtype=np.float32)
        ep_off = ep + en * 12.0

        # Evaluate 1-bounce in chunks to keep RAM tiny
        chunk_sz = 2048
        E_bounce = np.zeros_like(E_dir)
        play_idx = np.nonzero(~lux_in_sky)[0]
        for start in range(0, len(play_idx), chunk_sz):
            sl = play_idx[start : start + chunk_sz]
            lp = lux_pos[sl]  # (C, 3)
            ln = lux_nrm[sl]  # (C, 3)
            diff = ep[None, :, :] - lp[:, None, :]  # (C, M, 3)
            d2 = np.sum(diff * diff, axis=2)  # (C, M)
            dist = np.sqrt(np.maximum(d2, 1.0))
            dir_v = diff / dist[:, :, None]
            cos_i = np.maximum(np.sum(ln[:, None, :] * dir_v, axis=2), 0.0)
            cos_j = np.maximum(np.sum(en[None, :, :] * (-dir_v), axis=2), 0.0)
            ff = (cos_i * cos_j) / (math.pi * np.maximum(d2, 256.0 + 0.5 * ea[None, :]))
            # Only test voxel visibility where potential bounce > 0.002
            pot = ff * np.max(ef, axis=1)[None, :]
            ci, ej = np.nonzero(pot > 0.002)
            if len(ci) > 0:
                vis = _vox_vis_batch(lp[ci] + ln[ci] * 12.0, ep_off[ej])
                w = ff[ci, ej] * vis
                # Accumulate weighted flux per luxel in chunk
                contrib = w[:, None] * ef[ej]
                np.add.at(E_bounce, sl[ci], contrib)

        E_total += E_bounce * 0.85
        # Bounce onto prop/overlay 6-face ambient cubes too!
        if n_probes > 0:
            p_play = np.nonzero(~probe_in_sky)[0]
            if len(p_play) > 0:
                pp = probe_pos[p_play]
                diff = ep[None, :, :] - pp[:, None, :]
                d2 = np.sum(diff * diff, axis=2)
                dist = np.sqrt(np.maximum(d2, 1.0))
                dir_v = diff / dist[:, :, None]
                cos_j = np.maximum(np.sum(en[None, :, :] * (-dir_v), axis=2), 0.0)
                ff = cos_j / (math.pi * np.maximum(d2, 256.0 + 0.5 * ea[None, :]))
                pot = ff * np.max(ef, axis=1)[None, :]
                pi, ej = np.nonzero(pot > 0.002)
                if len(pi) > 0:
                    vis = _vox_vis_batch(pp[pi], ep_off[ej])
                    w = (ff[pi, ej] * vis * 0.85)[:, None] * ef[ej]  # (K, 3)
                    ax_w = np.maximum(dir_v[pi, ej] @ cube_axes.T, 0.0)  # (K, 6)
                    np.add.at(probe_cubes, p_play[pi], ax_w[:, :, None] * w[:, None, :])

    # Constant multi-bounce tail + subtle ground bounce on 3D-skybox props so they don't look flat grey
    E_total[~lux_in_sky] += 0.008
    if n_probes > 0:
        probe_cubes[~probe_in_sky] += 0.008
        if np.any(probe_in_sky):
            g_bounce = (sun_col * 0.08 + amb_col * 0.14)[None, None, :]
            probe_cubes[probe_in_sky, 0:4, :] += g_bounce * 0.65
            probe_cubes[probe_in_sky, 5:6, :] += g_bounce

    # ------------------------------------------------------------------
    # 5. Connected-Component Shell Labeling for Detached-Room Culling (e.g. rm_remote_room)
    # ------------------------------------------------------------------
    # Flood-fill open voxels from each playable entity/brush interior to isolate sealed remote rooms!
    pvs_components: list[dict[str, Any]] = []
    comp_grid = np.full(solid_grid.shape, -1, dtype=np.int32)
    try:
        from collections import deque

        # Mark exterior outside-world voxels as solid boundary by flood-filling from grid boundary (0,0,0)
        # Wait: skybox shells enclose rooms; open space OUTSIDE all skybox shells is the void!
        # Flood-fill from corners of `solid_grid` to mark void as -2!
        # Build sealed-shell grid (opaque world + skybox brushes) so void flood-fill separates detached sealed rooms!
        shell_grid = solid_grid.copy()
        for b in brushes:
            if b.get("category") == "skybox" and b.get("mins") and b.get("maxs"):
                mn, mx = b["mins"], b["maxs"]
                ix0 = max(0, int(math.floor((float(mn[0]) - float(v_min[0])) / float(vox_size[0]))))
                iy0 = max(0, int(math.floor((float(mn[1]) - float(v_min[1])) / float(vox_size[1]))))
                iz0 = max(0, int(math.floor((float(mn[2]) - float(v_min[2])) / float(vox_size[2]))))
                ix1 = min(int(dims[0]), int(math.ceil((float(mx[0]) - float(v_min[0])) / float(vox_size[0]))))
                iy1 = min(int(dims[1]), int(math.ceil((float(mx[1]) - float(v_min[1])) / float(vox_size[1]))))
                iz1 = min(int(dims[2]), int(math.ceil((float(mx[2]) - float(v_min[2])) / float(vox_size[2]))))
                if ix1 > ix0 and iy1 > iy0 and iz1 > iz0:
                    shell_grid[ix0:ix1, iy0:iy1, iz0:iz1] = True

        void_mask = np.zeros_like(shell_grid)
        q: deque[tuple[int, int, int]] = deque()
        sx_n, sy_n, sz_n = shell_grid.shape
        for x in (0, sx_n - 1):
            for y in range(sy_n):
                for z in range(sz_n):
                    if not shell_grid[x, y, z] and not void_mask[x, y, z]:
                        void_mask[x, y, z] = True
                        q.append((x, y, z))
        while q:
            cx, cy, cz = q.popleft()
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if 0 <= nx < sx_n and 0 <= ny < sy_n and 0 <= nz < sz_n:
                    if not shell_grid[nx, ny, nz] and not void_mask[nx, ny, nz]:
                        void_mask[nx, ny, nz] = True
                        q.append((nx, ny, nz))

        # Now flood-fill interior open rooms (not sealed-shell and not void)
        comp_id = 0
        for x in range(1, sx_n - 1):
            for y in range(1, sy_n - 1):
                for z in range(1, sz_n - 1):
                    if shell_grid[x, y, z] or void_mask[x, y, z] or comp_grid[x, y, z] >= 0:
                        continue
                    q.append((x, y, z))
                    comp_grid[x, y, z] = comp_id
                    mn_c = [x, y, z]
                    mx_c = [x, y, z]
                    cnt_v = 0
                    while q:
                        cx, cy, cz = q.popleft()
                        cnt_v += 1
                        if cx < mn_c[0]: mn_c[0] = cx
                        if cy < mn_c[1]: mn_c[1] = cy
                        if cz < mn_c[2]: mn_c[2] = cz
                        if cx > mx_c[0]: mx_c[0] = cx
                        if cy > mx_c[1]: mx_c[1] = cy
                        if cz > mx_c[2]: mx_c[2] = cz
                        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                            nx, ny, nz = cx + dx, cy + dy, cz + dz
                            if 0 <= nx < sx_n and 0 <= ny < sy_n and 0 <= nz < sz_n:
                                if not shell_grid[nx, ny, nz] and not void_mask[nx, ny, nz] and comp_grid[nx, ny, nz] < 0:
                                    comp_grid[nx, ny, nz] = comp_id
                                    q.append((nx, ny, nz))
                    if cnt_v >= 4:
                        pvs_components.append(
                            {
                                "comp": comp_id,
                                "_voxels": cnt_v,
                                "mins": [
                                    round(float(v_min[0]) + mn_c[0] * float(vox_size[0]) - 16.0, 1),
                                    round(float(v_min[1]) + mn_c[1] * float(vox_size[1]) - 16.0, 1),
                                    round(float(v_min[2]) + mn_c[2] * float(vox_size[2]) - 16.0, 1),
                                ],
                                "maxs": [
                                    round(float(v_min[0]) + (mx_c[0] + 1) * float(vox_size[0]) + 16.0, 1),
                                    round(float(v_min[1]) + (mx_c[1] + 1) * float(vox_size[1]) + 16.0, 1),
                                    round(float(v_min[2]) + (mx_c[2] + 1) * float(vox_size[2]) + 16.0, 1),
                                ],
                            }
                        )
                    comp_id += 1

        # Merge any component whose bounds overlap the main (largest) component so spawn rooms / under-deck cavities
        # in normal maps are never falsely culled, while truly detached sealed rooms stay isolated!
        if len(pvs_components) > 1:
            main_c = max(pvs_components, key=lambda c: c["_voxels"])
            m_id = int(main_c["comp"])
            m_mn, m_mx = list(main_c["mins"]), list(main_c["maxs"])
            merged_ids: set[int] = set()
            changed = True
            while changed:
                changed = False
                for pc in pvs_components:
                    cid = int(pc["comp"])
                    if cid == m_id or cid in merged_ids:
                        continue
                    mn, mx = pc["mins"], pc["maxs"]
                    if (
                        mn[0] <= m_mx[0] + 48.0 and mx[0] >= m_mn[0] - 48.0
                        and mn[1] <= m_mx[1] + 48.0 and mx[1] >= m_mn[1] - 48.0
                        and mn[2] <= m_mx[2] + 48.0 and mx[2] >= m_mn[2] - 48.0
                    ):
                        merged_ids.add(cid)
                        for a_i in range(3):
                            m_mn[a_i] = min(m_mn[a_i], mn[a_i])
                            m_mx[a_i] = max(m_mx[a_i], mx[a_i])
                        changed = True
            if merged_ids:
                for cid in merged_ids:
                    comp_grid[comp_grid == cid] = m_id
                main_c["mins"] = m_mn
                main_c["maxs"] = m_mx
                pvs_components = [pc for pc in pvs_components if int(pc["comp"]) not in merged_ids]
        for pc in pvs_components:
            pc.pop("_voxels", None)
    except Exception:
        pvs_components = []

    def _comp_of_pt(pt: np.ndarray) -> int:
        if len(pvs_components) <= 1:
            return -1
        ix = int(math.floor((float(pt[0]) - float(v_min[0])) / float(vox_size[0])))
        iy = int(math.floor((float(pt[1]) - float(v_min[1])) / float(vox_size[1])))
        iz = int(math.floor((float(pt[2]) - float(v_min[2])) / float(vox_size[2])))
        if 0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]:
            c = int(comp_grid[ix, iy, iz])
            if c >= 0:
                return c
        return -1

    # ------------------------------------------------------------------
    # 6. Height-Sorted Shelf Pack into `log2_6_14` Lightmap Atlas PNG
    # ------------------------------------------------------------------
    # Dilate luxels buried inside adjacent solid brushes so brush-seam edges never bleed black
    bplanes: list[tuple[np.ndarray, np.ndarray]] = []
    bmn_l: list[list[float]] = []
    bmx_l: list[list[float]] = []
    for b in brushes:
        if b.get("category") != "world" or b.get("no_cast") or not b.get("faces") or not b.get("mins"):
            continue
        if any(
            not _mat_is_occluder((f.get("material") or "").upper())
            and not (f.get("material") or "").upper().startswith("TOOLS/")
            for f in b["faces"]
        ):
            continue
        N_b = np.asarray([f["normal"] for f in b["faces"]], dtype=np.float32)
        D_b = np.asarray([float(np.dot(f["normal"], f["verts"][0])) for f in b["faces"]], dtype=np.float32)
        if len(N_b) < 4:
            continue
        bplanes.append((N_b, D_b))
        bmn_l.append(b["mins"])
        bmx_l.append(b["maxs"])
    if bplanes:
        bmn_a = np.asarray(bmn_l, dtype=np.float32)
        bmx_a = np.asarray(bmx_l, dtype=np.float32)
        for pt, (s0, s1) in zip(patches, patch_offsets):
            if pt["kind"] not in ("brush", "disp_grid"):
                continue
            q = lux_pos[s0:s1] + lux_nrm[s0:s1] * 1.0
            lo, hi = q.min(0), q.max(0)
            cand = np.nonzero(np.all((bmn_a < hi + 0.5) & (bmx_a > lo - 0.5), axis=1))[0]
            if len(cand) == 0:
                continue
            bad = np.zeros(s1 - s0, dtype=bool)
            for bi in cand:
                bad |= np.all(q @ bplanes[bi][0].T < bplanes[bi][1] - 0.05, axis=1)
            if not bad.any() or bad.all():
                continue
            h_p, w_p = pt["h"], pt["w"]
            E_p = E_total[s0:s1].reshape(h_p, w_p, 3).copy()
            ok_p = ~bad.reshape(h_p, w_p)
            for _ in range(4):
                if ok_p.all():
                    break
                pe = np.pad(E_p * ok_p[..., None], ((1, 1), (1, 1), (0, 0)))
                po = np.pad(ok_p.astype(np.float32), 1)
                acc = sum(pe[1 + dy : 1 + dy + h_p, 1 + dx : 1 + dx + w_p] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                cn = sum(po[1 + dy : 1 + dy + h_p, 1 + dx : 1 + dx + w_p] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                new = (~ok_p) & (cn > 0)
                E_p[new] = acc[new] / cn[new][:, None]
                ok_p |= new
            E_total[s0:s1] = E_p.reshape(-1, 3)

    # Encode all luxels at once into uint8 RGB (`log2_6_14`)
    enc_f = np.zeros_like(E_total)
    pos_m = E_total > 0.0
    enc_f[pos_m] = (np.log2(E_total[pos_m] + (1.0 / 64.0)) + 6.0) * (255.0 / 14.0)
    enc_u8 = np.clip(np.rint(enc_f), 0.0, 255.0).astype(np.uint8)

    pvc_cache: dict[str, str] = {}
    for pt, (s0, s1) in zip(patches, patch_offsets):
        if pt["kind"] == "prop_vc":
            b64_vc = base64.b64encode(enc_u8[s0:s1].tobytes()).decode("ascii")
            entities[pt["ref"]]["baked_vc_b64"] = b64_vc
            pvc_cache[str(pt["ref"])] = b64_vc

    atlas_indices = [i for i in range(len(patches)) if patches[i]["kind"] != "prop_vc"]
    order_p = sorted(atlas_indices, key=lambda i: (-patches[i]["h"], -patches[i]["w"]))
    atlas_w = 1024
    shelf_x, shelf_y, shelf_h = 4, 0, 4
    placements: dict[int, tuple[int, int]] = {}
    for pi in order_p:
        pw, ph = patches[pi]["w"] + 2, patches[pi]["h"] + 2
        if shelf_x + pw > atlas_w:
            shelf_x = 0
            shelf_y += shelf_h
            shelf_h = 0
        if shelf_y + ph > 4096:
            continue
        placements[pi] = (shelf_x + 1, shelf_y + 1)
        shelf_x += pw
        shelf_h = max(shelf_h, ph)

    raw_h = max(16, shelf_y + shelf_h)
    atlas_h = 16
    while atlas_h < raw_h and atlas_h < 4096:
        atlas_h <<= 1
    atlas_rgba = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    atlas_rgba[:, :, 3] = 255
    atlas_rgba[:3, :3, :3] = 0x6E  # 1.0 fallback texel

    for pi, (ox, oy) in placements.items():
        pt = patches[pi]
        s0, s1 = patch_offsets[pi]
        pw, ph = pt["w"], pt["h"]
        block = enc_u8[s0:s1].reshape(ph, pw, 3)
        atlas_rgba[oy : oy + ph, ox : ox + pw, :3] = block
        # 1-px border clamping so bilinear filtering never bleeds between patches
        atlas_rgba[oy - 1, ox : ox + pw, :3] = block[0, :, :]
        atlas_rgba[oy + ph, ox : ox + pw, :3] = block[-1, :, :]
        atlas_rgba[oy - 1 : oy + ph + 1, ox - 1, :3] = atlas_rgba[oy - 1 : oy + ph + 1, ox, :3]
        atlas_rgba[oy - 1 : oy + ph + 1, ox + pw, :3] = atlas_rgba[oy - 1 : oy + ph + 1, ox + pw - 1, :3]

    png_bytes = _png_rgba(atlas_w, atlas_h, atlas_rgba.tobytes())
    lightmap_info = {
        "width": atlas_w,
        "height": atlas_h,
        "scale": 1.0,
        "encoding": "log2_6_14",
        "hdr": True,
        "face_count": len(placements),
        "overflow_count": len(atlas_indices) - len(placements),
        "data_uri": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
    }

    # Assign lightmap UVs onto brush faces, displacements, and 3D skybox faces
    inv_w, inv_h = 1.0 / atlas_w, 1.0 / atlas_h
    bsp_world_luvs = [1.5 * inv_w, 1.5 * inv_h] * (n_disp_tris * 3)
    sky3d_world_luvs = [1.5 * inv_w, 1.5 * inv_h] * (s3_tris_local * 3)
    brush_luvs_cache: dict[str, list[list[float]]] = {}
    brush_comp_cache: dict[str, int] = {}

    for pi, (ox, oy) in placements.items():
        pt = patches[pi]
        pw, ph = pt["w"], pt["h"]
        kind = pt["kind"]
        if kind == "brush":
            b_idx, f_idx = pt["ref"]
            f = brushes[b_idx]["faces"][f_idx]
            luvs = [
                [
                    round((ox + 0.5 + float(lu) * (pw - 1)) * inv_w, 5),
                    round((oy + 0.5 + float(lv) * (ph - 1)) * inv_h, 5),
                ]
                for lu, lv in zip(pt["v_lu"], pt["v_lv"])
            ]
            f["luvs"] = luvs
            brush_luvs_cache[f"{b_idx}:{f_idx}"] = luvs
            if len(pvs_components) > 1:
                fc = _comp_of_pt(pt["pos"].mean(axis=0) + pt["nrm"][0] * 12.0)
                if fc < 0:
                    # Void-facing exterior face (e.g., outside of a detached remote room): assign nearest component box
                    b_dict = brushes[b_idx]
                    b_ctr = np.asarray(b_dict.get("center") or pt["pos"].mean(axis=0), dtype=np.float32)
                    best_d2 = 1e18
                    for pc in pvs_components:
                        mn, mx = pc["mins"], pc["maxs"]
                        dx = max(mn[0] - float(b_ctr[0]), 0.0, float(b_ctr[0]) - mx[0])
                        dy = max(mn[1] - float(b_ctr[1]), 0.0, float(b_ctr[1]) - mx[1])
                        dz = max(mn[2] - float(b_ctr[2]), 0.0, float(b_ctr[2]) - mx[2])
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best_d2:
                            best_d2 = d2
                            fc = int(pc["comp"])
                if fc >= 0:
                    f["comp"] = fc
                    brush_comp_cache[f"{b_idx}:{f_idx}"] = fc
        elif kind == "disp_grid":
            ti0, k = pt["ref"]
            for r_i in range(k):
                for c_i in range(k):
                    u00, v00 = round((ox + 0.5 + c_i) * inv_w, 5), round((oy + 0.5 + r_i) * inv_h, 5)
                    u01, v01 = round((ox + 0.5 + c_i + 1) * inv_w, 5), round((oy + 0.5 + r_i) * inv_h, 5)
                    u11, v11 = round((ox + 0.5 + c_i + 1) * inv_w, 5), round((oy + 0.5 + r_i + 1) * inv_h, 5)
                    u10, v10 = round((ox + 0.5 + c_i) * inv_w, 5), round((oy + 0.5 + r_i + 1) * inv_h, 5)
                    base = (ti0 + (r_i * k + c_i) * 2) * 6
                    # tri0 = (p00, p01, p11), tri1 = (p00, p11, p10)
                    bsp_world_luvs[base : base + 12] = [u00, v00, u01, v01, u11, v11, u00, v00, u11, v11, u10, v10]
        elif kind == "disp_tri":
            ti0 = pt["ref"]
            u0, v0 = round((ox + 0.5) * inv_w, 5), round((oy + 0.5) * inv_h, 5)
            u1, v1 = round((ox + 1.5) * inv_w, 5), round((oy + 0.5) * inv_h, 5)
            u2, v2 = round((ox + 0.5) * inv_w, 5), round((oy + 1.5) * inv_h, 5)
            bsp_world_luvs[ti0 * 6 : ti0 * 6 + 6] = [u0, v0, u1, v1, u2, v2]
        elif kind == "sky3d_tri":
            ti0 = pt["ref"]
            u0, v0 = round((ox + 0.5) * inv_w, 5), round((oy + 0.5) * inv_h, 5)
            u1, v1 = round((ox + 1.5) * inv_w, 5), round((oy + 0.5) * inv_h, 5)
            u2, v2 = round((ox + 0.5) * inv_w, 5), round((oy + 1.5) * inv_h, 5)
            sky3d_world_luvs[ti0 * 6 : ti0 * 6 + 6] = [u0, v0, u1, v1, u2, v2]

    # Assign ambient cubes, sun_vis, and PVS comps onto entities, overlays, and 3D skybox props
    ent_cache: dict[str, Any] = {}
    ov_cache: dict[str, Any] = {}
    sky_prop_cache: dict[str, Any] = {}
    for pi, (kind, idx, pt_p, in_sk) in enumerate(prop_probes):
        cube_list = [round(float(x), 4) for x in probe_cubes[pi].ravel()]
        svis = round(float(probe_sun_vis[pi]), 3)
        comp = -1 if in_sk else _comp_of_pt(pt_p)
        if kind == "ent":
            entities[idx]["ambient_cube"] = cube_list
            entities[idx]["sun_vis"] = svis
            if comp >= 0:
                entities[idx]["comp"] = comp
            ent_cache[str(idx)] = [cube_list, svis, comp]
        elif kind == "ov":
            overlays[idx]["ambient_cube"] = cube_list
            overlays[idx]["sun_vis"] = svis
            if comp >= 0:
                overlays[idx]["comp"] = comp
            ov_cache[str(idx)] = [cube_list, svis, comp]
        elif kind == "sky3d_prop":
            sky3d_props[idx]["ambient_cube"] = cube_list
            sky3d_props[idx]["sun_vis"] = svis
            sky_prop_cache[str(idx)] = [cube_list, svis]

    bsp_world_tri_comps: list[int] = []
    if len(pvs_components) > 1 and n_disp_tris > 0:
        dv_c = np.asarray(bsp_world_verts[: n_disp_tris * 27], dtype=np.float32).reshape(n_disp_tris, 3, 9)
        ctrs = dv_c[:, :, :3].mean(axis=1) + dv_c[:, :, 3:6].mean(axis=1) * 12.0
        bsp_world_tri_comps = [_comp_of_pt(c) for c in ctrs]

    result = {
        "lightmap": lightmap_info,
        "bsp_world_luvs": bsp_world_luvs,
        "sky3d_world_luvs": sky3d_world_luvs,
        "pvs_components": pvs_components if len(pvs_components) > 1 else [],
        "bsp_world_tri_comps": bsp_world_tri_comps,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "brush_luvs": brush_luvs_cache,
            "brush_comps": brush_comp_cache,
            "ents": ent_cache,
            "pvc": pvc_cache,
            "ovs": ov_cache,
            "sky_props": sky_prop_cache,
            "result": result,
        }
        cache_path.write_bytes(zlib.compress(json.dumps(payload).encode("utf-8"), level=3))
    except Exception:
        pass
    return result


def _apply_cached_bake(
    cached: dict[str, Any],
    brushes: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    sky3d_props: list[dict[str, Any]],
    overlays: list[dict[str, Any]],
) -> bool:
    brush_luvs = cached.get("brush_luvs") or {}
    brush_comps = cached.get("brush_comps") or {}
    for k, luvs in brush_luvs.items():
        b_s, f_s = k.split(":")
        bi, fi = int(b_s), int(f_s)
        if bi >= len(brushes) or fi >= len(brushes[bi].get("faces", [])):
            return False
        brushes[bi]["faces"][fi]["luvs"] = luvs
        if k in brush_comps:
            brushes[bi]["faces"][fi]["comp"] = brush_comps[k]
    for k, val in (cached.get("pvc") or {}).items():
        ei = int(k)
        if ei < len(entities):
            entities[ei]["baked_vc_b64"] = val
    for k, val in (cached.get("ents") or {}).items():
        ei = int(k)
        if ei >= len(entities):
            return False
        entities[ei]["ambient_cube"] = val[0]
        entities[ei]["sun_vis"] = val[1]
        if val[2] >= 0:
            entities[ei]["comp"] = val[2]
    for k, val in (cached.get("ovs") or {}).items():
        oi = int(k)
        if oi >= len(overlays):
            return False
        overlays[oi]["ambient_cube"] = val[0]
        overlays[oi]["sun_vis"] = val[1]
        if val[2] >= 0:
            overlays[oi]["comp"] = val[2]
    for k, val in (cached.get("sky_props") or {}).items():
        si = int(k)
        if si >= len(sky3d_props):
            return False
        sky3d_props[si]["ambient_cube"] = val[0]
        sky3d_props[si]["sun_vis"] = val[1]
    return True
