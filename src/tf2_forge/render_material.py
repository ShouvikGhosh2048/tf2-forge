"""Shared VMT material classification, pickup model mapping, and tonemap parsing.

Pure standard-library core shared by both the headless ModernGL renderer (`tf2_forge.studio`)
and the browser WebGL previewer (`tf2_forge.preview`) so material modes (opaque, alphatest,
translucent/glass, water, additive, unlit/selfillum, tint, `$nocull`) and HDR tonemap/bloom
settings match across both renderers and Source Engine.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

MODE_OPAQUE = 0
MODE_ALPHATEST = 1
MODE_TRANSLUCENT = 2
MODE_WATER = 3
MODE_ADDITIVE = 4
MODE_REFRACT = 5

# Shared visible structural brush entity classes across preview (.py/.bsp) and studio
VISIBLE_BRUSH_ENTITIES: frozenset[str] = frozenset(
    {
        "func_detail",
        "func_brush",
        "func_door",
        "func_door_rotating",
        "func_rotating",
        "func_movelinear",
        "func_button",
        "func_illusionary",
        "func_wall",
        "func_wall_toggle",
        "func_breakable",
        "func_lod",
        "func_tracktrain",
    }
)

# Canonical TF2 item pickup entity -> stock `.mdl` path (shared by studio & preview)
ITEM_PICKUP_MODELS: dict[str, str] = {
    "item_healthkit_small": "models/items/medkit_small.mdl",
    "item_healthkit_medium": "models/items/medkit_medium.mdl",
    "item_healthkit_full": "models/items/medkit_large.mdl",
    "item_ammopack_small": "models/items/ammopack_small.mdl",
    "item_ammopack_medium": "models/items/ammopack_medium.mdl",
    "item_ammopack_full": "models/items/ammopack_large.mdl",
}

_UNLIT_SHADERS = frozenset(
    {
        "unlitgeneric",
        "sprite",
        "spritecard",
        "unlittwotexture",
        "monitorscreen",
        "modulate",
        "decalmodulate",
    }
)

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")
_KV_TOK = re.compile(r'//[^\n]*|"([^"\n]*)"|([{}])|([^\s{}"]+)')

IDENTITY_UV_TRANSFORM: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def source_horizontal_fov(fov_4x3_deg: float, aspect: float) -> float:
    """Convert Source Engine's 4:3-based `fov_desired` into actual horizontal FOV at `aspect`."""
    aspect = max(0.1, float(aspect))
    half_43 = math.tan(math.radians(float(fov_4x3_deg)) * 0.5)
    return math.degrees(2.0 * math.atan(half_43 * (aspect / (4.0 / 3.0))))


def parse_vmt_kv(text: str) -> dict[str, Any]:
    """Parse Source KeyValues VMT text preserving nested DX9/HDR and patch blocks."""
    toks: list[tuple[str, str]] = []
    for m in _KV_TOK.finditer(text):
        if m.group(0).startswith("//"):
            continue
        if m.group(2):
            toks.append(("b", m.group(2)))
        else:
            toks.append(("s", m.group(1) if m.group(1) is not None else m.group(3)))
    pos = 0

    def _block() -> dict[str, Any]:
        nonlocal pos
        out: dict[str, Any] = {}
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
                out[key] = _block()
            elif toks[pos][0] == "s":
                out.setdefault(key, toks[pos][1])
                pos += 1
        return out

    return _block()


def parse_texture_transform(raw: str) -> tuple[float, float, float, float, float, float]:
    """Parse Source `$basetexturetransform` into 2x3 affine matrix `(a, b, c, d, tx, ty)`."""
    if not raw or not raw.strip():
        return IDENTITY_UV_TRANSFORM
    tokens = raw.strip().lower().split()
    cx, cy = 0.5, 0.5
    sx, sy = 1.0, 1.0
    rot_deg = 0.0
    tx, ty = 0.0, 0.0
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        try:
            if tok == "center" and i + 2 < n:
                cx, cy = float(tokens[i + 1]), float(tokens[i + 2])
                i += 3
            elif tok == "scale" and i + 2 < n:
                sx, sy = float(tokens[i + 1]), float(tokens[i + 2])
                i += 3
            elif tok == "rotate" and i + 1 < n:
                rot_deg = float(tokens[i + 1])
                i += 2
            elif tok == "translate" and i + 2 < n:
                tx, ty = float(tokens[i + 1]), float(tokens[i + 2])
                i += 3
            else:
                i += 1
        except ValueError:
            i += 1
    rad = math.radians(rot_deg)
    cs, sn = math.cos(rad), math.sin(rad)
    a = cs * sx
    b = -sn * sy
    c = sn * sx
    d = cs * sy
    ox = cx + tx - (a * cx + b * cy)
    oy = cy + ty - (c * cx + d * cy)
    return (round(a, 6), round(b, 6), round(c, 6), round(d, 6), round(ox, 6), round(oy, 6))


@dataclass(slots=True)
class MaterialSpec:
    """Canonical rendering semantics parsed from a Source `.vmt` material."""

    name: str
    shader: str = ""
    basetexture: str | None = None
    basetexture2: str | None = None
    blendmodulatetexture: str | None = None
    selfillummask: str | None = None
    normalmap: str | None = None
    bottom_material: str | None = None
    underwater_overlay: str | None = None
    mode: int = MODE_OPAQUE  # 0 opaque, 1 alphatest, 2 translucent, 3 water, 4 additive, 5 refract
    tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)  # sRGB RGB + alpha
    water_color: tuple[float, float, float] = (0.10, 0.25, 0.25)  # sRGB RGB
    water_fog_start: float = -100.0
    water_fog_end: float = 400.0
    refract_amount: float = 0.0
    reflect: float = 0.0
    alpha_ref: float = 0.5
    uv_transform: tuple[float, float, float, float, float, float] = IDENTITY_UV_TRANSFORM
    unlit: bool = False
    selfillum: bool = False
    nocull: bool = False
    nofog: bool = False
    skip: bool = False

    @property
    def alpha_cutout(self) -> bool:
        return self.mode == MODE_ALPHATEST

    @property
    def translucent(self) -> bool:
        return self.mode in (MODE_TRANSLUCENT, MODE_WATER, MODE_ADDITIVE, MODE_REFRACT)

    def tint_linear(self) -> tuple[float, float, float, float]:
        return (
            max(0.0, self.tint[0]) ** 2.2,
            max(0.0, self.tint[1]) ** 2.2,
            max(0.0, self.tint[2]) ** 2.2,
            self.tint[3],
        )

    def water_color_linear(self) -> tuple[float, float, float]:
        return (
            max(0.0, self.water_color[0]) ** 2.2,
            max(0.0, self.water_color[1]) ** 2.2,
            max(0.0, self.water_color[2]) ** 2.2,
        )

    def to_preview_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "unlit": self.unlit,
            "selfillum": self.selfillum,
            "nocull": self.nocull,
            "tint": [round(c, 4) for c in self.tint],
            "water_color": [round(c, 4) for c in self.water_color],
            "reflect": round(self.reflect, 4),
            "alpha_cutout": self.alpha_cutout,
            "alpha_ref": round(self.alpha_ref, 4),
            "uv_transform": list(self.uv_transform),
        }


def _norm_tex_path(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.replace("\\", "/").strip().strip('"').lstrip("/")
    return cleaned or None


def _parse_rgb(raw: str, default: tuple[float, float, float], *, clamp_hi: bool = True) -> tuple[float, float, float]:
    s = (raw or "").strip()
    nums = [float(x) for x in _NUM_RE.findall(s)]
    if len(nums) < 3:
        return default
    c = nums[:3]
    if s.startswith("{"):
        c = [x / 255.0 for x in c]
    elif s.startswith("["):
        pass
    elif max(c) > 4.0:
        c = [x / 255.0 for x in c]
    if clamp_hi:
        return (max(0.0, min(1.0, c[0])), max(0.0, min(1.0, c[1])), max(0.0, min(1.0, c[2])))
    return (max(0.0, c[0]), max(0.0, c[1]), max(0.0, c[2]))


def classify_vmt(name: str, shader: str, params: Mapping[str, Any]) -> MaterialSpec:
    """Classify a parsed VMT `(shader, params)` into a canonical `MaterialSpec`."""
    low_name = name.lower().replace("\\", "/").strip("/")
    sh = (shader or "").lower().strip()
    spec = MaterialSpec(name=low_name, shader=sh)
    if "/tools/" in f"/{low_name}" or low_name.startswith("tools/") or low_name == "tools":
        spec.skip = True

    def g(key: str, default: str = "0") -> str:
        val = params.get(key)
        if val is None or isinstance(val, dict):
            return default
        return str(val).strip()

    spec.basetexture = _norm_tex_path(g("$basetexture", "")) or _norm_tex_path(g("$hdrbasetexture", ""))

    if sh in ("refract", "refract_dx90", "refract_dx80") or sh.startswith("refract"):
        spec.mode = MODE_REFRACT
        spec.normalmap = _norm_tex_path(g("$normalmap", "")) or _norm_tex_path(g("$dudvmap", ""))
        try:
            spec.refract_amount = max(0.0, min(1.0, abs(float(g("$refractamount", "0.08")))))
        except ValueError:
            spec.refract_amount = 0.08
        rt_raw = g("$refracttint", "")
        if rt_raw:
            rgb = _parse_rgb(rt_raw, (1.0, 1.0, 1.0), clamp_hi=False)
            spec.tint = (rgb[0], rgb[1], rgb[2], 1.0)
        if spec.basetexture is None:
            spec.basetexture = spec.normalmap or "__white__"
    elif sh in ("water", "eyes", "water_dx9"):
        spec.mode = MODE_WATER
        spec.water_color = _parse_rgb(g("$fogcolor", "{20 60 60}"), (0.10, 0.25, 0.25))
        spec.normalmap = _norm_tex_path(g("$normalmap", "")) or _norm_tex_path(g("$bumpmap", ""))
        spec.bottom_material = _norm_tex_path(g("$bottommaterial", ""))
        spec.underwater_overlay = _norm_tex_path(g("$underwateroverlay", ""))
        try:
            spec.water_fog_start = float(g("$fogstart", "-100"))
        except ValueError:
            spec.water_fog_start = -100.0
        try:
            spec.water_fog_end = float(g("$fogend", "400"))
        except ValueError:
            spec.water_fog_end = 400.0
        try:
            spec.refract_amount = max(0.0, min(1.0, abs(float(g("$refractamount", "0.3")))))
        except ValueError:
            spec.refract_amount = 0.3
        rt_raw = g("$refracttint", "")
        if rt_raw:
            rgb = _parse_rgb(rt_raw, (1.0, 1.0, 1.0), clamp_hi=False)
            spec.tint = (rgb[0], rgb[1], rgb[2], 1.0)
        if spec.basetexture is None:
            spec.basetexture = "__white__"
    elif g("$alphatest") == "1":
        spec.mode = MODE_ALPHATEST
        try:
            ref_val = float(g("$alphatestreference", "0.5"))
            spec.alpha_ref = max(0.01, min(0.99, ref_val))
        except ValueError:
            spec.alpha_ref = 0.5
    elif g("$translucent") == "1" or g("$vertexalpha") == "1":
        spec.mode = MODE_TRANSLUCENT

    if g("$additive") == "1":
        spec.mode = MODE_ADDITIVE

    btt = g("$basetexturetransform", "")
    if btt:
        spec.uv_transform = parse_texture_transform(btt)

    if sh in _UNLIT_SHADERS:
        spec.unlit = True
    if sh in ("modulate", "decalmodulate"):
        spec.skip = True
    if g("$selfillum") == "1":
        spec.selfillum = True
    sim = _norm_tex_path(g("$selfillummask", ""))
    if sim:
        spec.selfillummask = sim
    if g("$nocull") == "1":
        spec.nocull = True
    if g("$nofog") == "1":
        spec.nofog = True

    if sh in ("worldvertextransition", "lightmapped_4wayblend", "multiblend"):
        bt2 = _norm_tex_path(g("$basetexture2", ""))
        if bt2:
            spec.basetexture2 = bt2
        bmt = _norm_tex_path(g("$blendmodulatetexture", ""))
        if bmt:
            spec.blendmodulatetexture = bmt

    if "$envmap" in params and sh.startswith("lightmappedgeneric"):
        env_nums = [float(x) for x in _NUM_RE.findall(g("$envmaptint", "1 1 1"))] or [1.0]
        spec.reflect = min(0.25, 0.35 * sum(env_nums) / len(env_nums))

    tint_raw = g("$color2", "") or g("$color", "")
    if tint_raw:
        rgb = _parse_rgb(tint_raw, (1.0, 1.0, 1.0), clamp_hi=False)
        spec.tint = (rgb[0], rgb[1], rgb[2], spec.tint[3])

    alpha_raw = g("$alpha", "")
    if alpha_raw:
        try:
            a = max(0.0, min(1.0, float(alpha_raw)))
            spec.tint = (spec.tint[0], spec.tint[1], spec.tint[2], a)
            if spec.mode == MODE_OPAQUE and a < 0.999:
                spec.mode = MODE_TRANSLUCENT
        except ValueError:
            pass

    return spec


def resolve_vmt_raw(
    read_vmt_text: Callable[[str], str | None],
    material_name: str,
    *,
    _depth: int = 0,
) -> tuple[str, dict[str, Any]] | None:
    """Resolve a VMT into `(shader, merged_params)` with `patch` and DX9/HDR fallback blocks merged."""
    if _depth > 4:
        return None
    text = read_vmt_text(material_name)
    if text is None:
        return None
    root = parse_vmt_kv(text)
    if not root:
        return None
    shader = next(iter(root))
    prm = root[shader]
    if not isinstance(prm, dict):
        return None
    if shader == "patch" and _depth < 4:
        inc_path = str(prm.get("include", "")).replace("\\", "/").strip()
        if inc_path.lower().startswith("materials/"):
            inc_path = inc_path[len("materials/") :]
        if inc_path.lower().endswith(".vmt"):
            inc_path = inc_path[:-4]
        base = resolve_vmt_raw(read_vmt_text, inc_path, _depth=_depth + 1)
        if base is None:
            return None
        base_shader, base_params = base
        merged = dict(base_params)
        for sec in ("insert", "replace"):
            if isinstance(prm.get(sec), dict):
                merged.update(prm[sec])
        return base_shader, merged

    merged = dict(prm)
    for k in list(merged):
        if isinstance(merged[k], dict) and k in (">=dx90", ">=dx90_20b", ">dx80", f"{shader}_hdr_dx9"):
            for a, b in merged[k].items():
                merged[a] = b
    return shader, merged


def resolve_vmt_from_catalog(
    read_vmt_text: Callable[[str], str | None],
    material_name: str,
    *,
    _depth: int = 0,
) -> MaterialSpec | None:
    """Resolve a VMT path (following `patch`/`include` and DX9/HDR blocks) into a `MaterialSpec`."""
    resolved = resolve_vmt_raw(read_vmt_text, material_name, _depth=_depth)
    if resolved is None:
        return None
    shader, params = resolved
    return classify_vmt(material_name, shader, params)


def extract_tonemap_settings(
    entities: Sequence[Any],
    *,
    is_hdr: bool = True,
) -> dict[str, Any]:
    """Read `env_tonemap_controller` settings wired from `logic_auto` (or Source defaults).

    Source Engine defaults to `bloom_scale = 1.0`, `auto_exposure_min = 0.5`, `auto_exposure_max = 2.0`
    when a compiled HDR map omits `env_tonemap_controller` — which is why unconfigured HDR maps
    exhibit heavy bloom in TF2.
    """
    controller_names: set[str] = set()
    for ent in entities:
        cls = (getattr(ent, "classname", None) or getattr(ent, "cls", "") or "").lower()
        if cls == "env_tonemap_controller":
            props = getattr(ent, "properties", None) if hasattr(ent, "properties") else ent
            tname = str(props.get("targetname", "")).strip().lower()
            if tname:
                controller_names.add(tname)

    has_controller = bool(controller_names)
    bloom_scale = 1.0 if is_hdr else 0.0
    ae_min = 0.5
    ae_max = 2.0

    if has_controller:
        # Only follow `logic_auto` outputs (fired on map spawn), not un-triggered relays
        for ent in entities:
            cls = (getattr(ent, "classname", None) or getattr(ent, "cls", "") or "").lower()
            if cls != "logic_auto":
                continue
            # Support both VMF Entity.connections and studio.bsp.Ent.kv
            conns = getattr(ent, "connections", None)
            if conns is not None:
                for c in conns:
                    if c.target.strip().lower() not in controller_names:
                        continue
                    inp = c.input_name.strip().lower()
                    try:
                        val = float(c.param)
                    except (TypeError, ValueError):
                        continue
                    if inp == "setbloomscale":
                        bloom_scale = max(0.0, min(2.0, val))
                    elif inp == "setautoexposuremin":
                        ae_min = max(0.1, min(4.0, val))
                    elif inp == "setautoexposuremax":
                        ae_max = max(0.1, min(4.0, val))
            elif hasattr(ent, "kv"):
                for k, v in ent.kv:
                    if not k.lower().startswith("on"):
                        continue
                    sep = "\x1b" if "\x1b" in v else ","
                    parts = v.split(sep)
                    if len(parts) < 3:
                        continue
                    tgt = parts[0].strip().lower()
                    inp = parts[1].strip().lower()
                    if tgt not in controller_names:
                        continue
                    try:
                        val = float(parts[2])
                    except (TypeError, ValueError):
                        continue
                    if inp == "setbloomscale":
                        bloom_scale = max(0.0, min(2.0, val))
                    elif inp == "setautoexposuremin":
                        ae_min = max(0.1, min(4.0, val))
                    elif inp == "setautoexposuremax":
                        ae_max = max(0.1, min(4.0, val))

    return {
        "has_controller": has_controller,
        "bloom_scale": round(bloom_scale, 3),
        "auto_exposure_min": round(ae_min, 3),
        "auto_exposure_max": round(ae_max, 3),
    }
