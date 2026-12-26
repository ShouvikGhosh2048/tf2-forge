"""Cached `.mdl`/`.phy` prop asset loader and semantic classifiers for geometry auditing.

Reuses `tf2_forge.preview.mdl_mesh.extract_mdl_mesh` for real 3D render-mesh extraction,
cleanly distinguishes exact triangle meshes from `.mdl` bbox or coarse fallback approximations,
and caches repeated assets across calls for fast warm audit runs.
"""

from __future__ import annotations

import struct
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

from tf2_forge.assets import AssetCatalog
from tf2_forge.audit.geo_math import HAS_NUMPY, LocalBVH, _np, v_cross, v_len, v_sub
from tf2_forge.maps.vmf import Vec3
from tf2_forge.preview.mdl_mesh import extract_mdl_mesh

MeshStatus = Literal["mesh", "mdl_bbox", "fallback_box"]
PropCategory = Literal[
    "skybox",
    "rail",
    "foliage",
    "rock",
    "light",
    "sign",
    "wire",
    "trim",
    "structure",
    "cover",
    "prop",
]

# Material classification helpers
_CLIP_MATERIALS = (
    "tools/toolsclip",
    "tools/toolsplayerclip",
    "tools/toolsblockbullets",
    "tools/toolsblockbullets2",
    "tools/toolsinvisible",
    "tools/toolsinvisibleladder",
    "tools/toolsnpcclip",
)

_NON_VISIBLE_TOOL_PREFIXES = ("tools/",)

_TERRAIN_TOKENS = (
    "nature/",
    "rock",
    "cliff",
    "dirt",
    "grass",
    "mud",
    "gravel",
    "ground",
    "sand",
    "snow",
    "blend",
)

# Model semantic token sets
_SKYBOX_TOKENS = ("_skybox", "skybox/", "skycards", "skycard", "vista_")
_RAIL_TOKENS = (
    "track_straight",
    "track_curve",
    "track_arc",
    "track_end",
    "track_slope",
    "track_midcap",
    "mine_track",
    "railroad_track",
)
_FOLIAGE_EXCLUDE_TOKENS = ("stackedlogs", "log_pile", "wood_pile", "lumber", "plank", "board")
_FOLIAGE_TOKENS = (
    "props_foliage/",
    "tree_",
    "trees/",
    "shrub",
    "bush",
    "grass",
    "fern",
    "ivy",
    "vine",
    "weed",
    "bramble",
    "cattail",
    "hedge",
    "foliage",
    "pine_",
    "oak_",
    "birch_",
    "stump",
    "moss",
    "lilypad",
)
_ROCK_TOKENS = (
    "rock",
    "boulder",
    "cliff",
    "rubble",
    "coal_pile",
    "dirt_pile",
    "gravel_pile",
    "stone_pile",
    "ore_pile",
)
_LIGHT_TOKENS = (
    "props_lights/",
    "light_fluorescent",
    "ceiling_lamp",
    "wall_lamp",
    "lamp",
    "lantern",
    "spotlight",
    "light_cone",
    "lightfixture",
    "sconce",
    "floodlight",
    "worklight",
    "bulb",
    "light_industrial",
    "light_cage",
    "light_bell",
    "overhead_light",
)
_SIGN_TOKENS = (
    "sign_",
    "/sign",
    "signs/",
    "poster",
    "billboard",
    "arrow",
    "banner",
    "chalkboard",
    "corkboard",
    "bulletin",
    "whiteboard",
    "plaque",
    "decal",
    "overlay",
    "logo",
)
_WIRE_TOKENS = ("wire", "cable", "rope", "powerline", "chain", "hose", "clothesline")
_TRIM_TOKENS = (
    "handrail",
    "railing",
    "ibeam",
    "truss",
    "beam",
    "girder",
    "rafter",
    "strut",
    "brace",
    "bracket",
    "pipe",
    "conduit",
    "gutter",
    "downspout",
    "vent",
    "duct",
    "air_intake",
    "intake",
    "hatch",
    "chimney",
    "window",
    "shutter",
    "doorframe",
    "door_frame",
    "awning",
    "canopy",
    "trim",
    "molding",
    "cornice",
    "corrugated",
    "cladding",
    "facade",
    "catwalk",
    "scaffold",
    "ladder",
    "stair",
    "fence",
    "barbfence",
    "barbwire",
    "grate",
    "grille",
    "shelf",
    "rack",
    "hook",
    "pulley",
    "valve",
    "crank",
    "gauge",
    "meter",
    "switch",
    "panel",
    "speaker",
    "clock",
    "alarm",
    "camera",
    "crossbeam",
    "arch",
    "overhang",
    "roof_",
    "eave",
    "gable",
    "balcony",
    "support",
    "pillar_trim",
    "cap_point_base",
    "track_bumper",
    "weathervane",
)
_STRUCTURE_TOKENS = (
    "bridge_",
    "tower",
    "building",
    "barn",
    "shed",
    "house",
    "silo",
    "crane",
    "derrick",
    "gantry",
    "trestle",
    "viaduct",
    "lightpole",
    "telephonepole",
    "powerpole",
    "pole_",
    "windmill",
    "watertower",
)
_COVER_TOKENS = (
    "crate",
    "barrel",
    "haybale",
    "hay_bale",
    "haypile",
    "grain_sack",
    "sack",
    "sandbag",
    "barrier",
    "barricade",
    "container",
    "dumpster",
    "tank",
    "machinery",
    "generator",
    "boiler",
    "turbine",
    "resupply_locker",
    "locker",
    "pallet",
    "truck",
    "van",
    "train_car",
    "boxcar",
    "flatcar",
    "coal_car",
    "minecart",
    "orecart",
    "cart",
    "tractor",
    "forklift",
    "bulldozer",
    "excavator",
    "cargo",
    "drum",
    "spool",
    "coil",
    "computer",
    "console",
    "cabinet",
    "desk",
    "table",
    "bench",
    "wood_pile",
    "log_pile",
    "timber_pile",
    "lumber",
    "stack",
    "bunker",
    "bollard",
    "concrete_block",
    "cement_bag",
    "anvil",
    "furnace",
    "kiln",
    "pump",
    "compressor",
    "transformer",
    "foundry_vat",
    "crucible",
    "cauldron",
    "shipping",
    "storage",
)


def normalize_model_path(raw: str) -> str:
    norm = raw.replace("\\", "/").strip().lstrip("/").lower()
    if norm and not norm.endswith(".mdl"):
        norm += ".mdl"
    return norm


def is_tool_material(mat: str) -> bool:
    m = mat.replace("\\", "/").strip().lower()
    return m.startswith(_NON_VISIBLE_TOOL_PREFIXES)


def is_clip_material(mat: str) -> bool:
    m = mat.replace("\\", "/").strip().lower()
    return m in _CLIP_MATERIALS or m.startswith(
        ("tools/toolsclip", "tools/toolsplayerclip", "tools/toolsblockbullets", "tools/toolsinvisible")
    )


def is_skybox_material(mat: str) -> bool:
    m = mat.replace("\\", "/").strip().lower()
    return m.startswith(("tools/toolsskybox", "skybox/"))


def is_nodraw_material(mat: str) -> bool:
    m = mat.replace("\\", "/").strip().lower()
    return m == "tools/toolsnodraw" or m.startswith("tools/toolsnodraw")


def is_water_material(mat: str) -> bool:
    m = mat.replace("\\", "/").strip().lower()
    return "water" in m and not m.startswith("tools/")


def is_terrain_material(mat: str) -> bool:
    m = mat.replace("\\", "/").strip().lower()
    return any(tok in m for tok in _TERRAIN_TOKENS)


def classify_prop_model(model_path: str) -> tuple[PropCategory, bool, bool]:
    """Classify a prop model path into `(category, mount_expected, cover_keyword)`."""
    p = model_path.lower()
    base = p.rsplit("/", 1)[-1]
    if any(tok in p for tok in _SKYBOX_TOKENS):
        return "skybox", True, False
    if any(tok in p for tok in _RAIL_TOKENS):
        return "rail", True, False
    if any(tok in p for tok in _FOLIAGE_TOKENS) and not any(tok in base for tok in _FOLIAGE_EXCLUDE_TOKENS):
        return "foliage", False, False
    if any(tok in p for tok in _LIGHT_TOKENS):
        return "light", True, False
    if any(tok in p for tok in _SIGN_TOKENS):
        return "sign", True, False
    if any(tok in p for tok in _WIRE_TOKENS):
        return "wire", True, False
    # Check specific fixture/trim tokens (e.g. generator_pipe, generator_valve, air_intake, hatch)
    # before broad cover keywords so mounted pipes/valves/hatches aren't misclassified as cover.
    if any(tok in base or tok in p for tok in _TRIM_TOKENS):
        return "trim", True, False
    if any(tok in base or tok in p for tok in _COVER_TOKENS) or any(tok in base for tok in _FOLIAGE_EXCLUDE_TOKENS):
        return "cover", False, True
    if any(tok in p for tok in _ROCK_TOKENS):
        return "rock", False, True
    if any(tok in p for tok in _STRUCTURE_TOKENS):
        return "structure", False, False
    return "prop", False, False


def count_phy_convex_hulls(phy_bytes: bytes) -> int:
    """Count convex hull pieces in a Valve Source `.phy` (VPhysics IVP) file safely in pure Python.

    Returns 0 if malformed/empty, >= 1 if valid VPhysics collision solids exist.
    """
    if len(phy_bytes) < 16:
        return 0
    try:
        header_size, _id, solid_count, _checksum = struct.unpack_from("<4i", phy_bytes, 0)
    except struct.error:
        return 0
    if header_size < 16 or header_size >= len(phy_bytes) or solid_count <= 0 or solid_count > 1024:
        return 0

    # Walk the first compact surface binary ledge tree (same structure as Source IVP)
    # Surface header starts at header_size: 4-byte size + 28-byte compactsurfaceheader_t + 36-byte legacy/mopp
    base = header_size + 4 + 28
    if base + 36 > len(phy_bytes):
        return solid_count
    try:
        root_rel = struct.unpack_from("<i", phy_bytes, base + 32)[0]
    except struct.error:
        return solid_count
    root = base + root_rel
    if root < base or root + 8 > len(phy_bytes):
        return solid_count

    hulls = 0
    todo = [root]
    visited: set[int] = set()
    while todo and len(visited) < 4096:
        pos = todo.pop()
        if pos in visited or pos < 0 or pos + 8 > len(phy_bytes):
            continue
        visited.add(pos)
        try:
            right_off, ledge_off = struct.unpack_from("<ii", phy_bytes, pos)
        except struct.error:
            break
        if right_off == 0:
            q = pos + ledge_off
            if 0 <= q and q + 16 <= len(phy_bytes):
                hulls += 1
        else:
            left_pos = pos + 28
            right_pos = pos + right_off
            if left_pos > pos and left_pos + 8 <= len(phy_bytes):
                todo.append(left_pos)
            if right_pos > pos and right_pos + 8 <= len(phy_bytes):
                todo.append(right_pos)
    return hulls if hulls > 0 else solid_count


@dataclass(slots=True)
class PropAsset:
    """Cached geometric & semantic descriptor for one unique `.mdl` asset."""

    model_path: str
    mesh_status: MeshStatus
    local_mins: Vec3
    local_maxs: Vec3
    local_size: Vec3
    verts: list[Vec3]
    tris: list[tuple[int, int, int]]
    total_area_local: float
    lod_used: int
    has_phy: bool | None  # None when catalog unavailable or model missing
    phy_hull_count: int
    category: PropCategory
    mount_expected: bool
    cover_keyword: bool
    pose_fallback: bool = False
    _bvh: LocalBVH | None = None
    _verts_np: Any = None

    def get_verts_np(self) -> Any:
        if not HAS_NUMPY or not self.verts:
            return None
        if self._verts_np is None:
            self._verts_np = _np.asarray(self.verts, dtype=_np.float64)
        return self._verts_np

    def get_bvh(self) -> LocalBVH | None:
        if self.mesh_status != "mesh" or not self.tris:
            return None
        if self._bvh is None:
            self._bvh = LocalBVH(self.verts, self.tris, leaf_size=8)
        return self._bvh


def _compute_mesh_verts_tris_area(
    positions: list[float],
    indices: list[int],
) -> tuple[list[Vec3], list[tuple[int, int, int]], float]:
    n_verts = len(positions) // 3
    verts: list[Vec3] = [(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]) for i in range(n_verts)]
    tris: list[tuple[int, int, int]] = []
    total_area = 0.0
    for k in range(0, len(indices) - 2, 3):
        i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            continue
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        a, b, c = verts[i0], verts[i1], verts[i2]
        area = 0.5 * v_len(v_cross(v_sub(b, a), v_sub(c, a)))
        if area > 1e-5:
            tris.append((i0, i1, i2))
            total_area += area
    return verts, tris, total_area


def _initial_pose(catalog, model, data):
    """Use the same first frame as review. Bind-pose geometry can face sideways."""
    entry = catalog.get(model)
    if entry is None:
        return False
    try:
        header = entry.read_head(192)
        # Static props and models without local animation can use the cheap LOD reader.
        if (
            len(header) < 192
            or struct.unpack_from("<I", header, 152)[0] & 0x10
            or not struct.unpack_from("<i", header, 188)[0]
        ):
            return False
        if not HAS_NUMPY:
            return True
        from tf2_forge.studio.files import GameFS
        from tf2_forge.studio.mdl import MDL

        positions, _, _, groups = MDL(GameFS(catalog), model).mesh()
        faces = _np.concatenate([tri for _, tri in groups])
        referenced = positions[faces.ravel()]
        lo, hi = referenced.min(0), referenced.max(0)
        data.positions = positions.ravel().tolist()
        data.indices = faces.ravel().tolist()
        data.mins, data.maxs = tuple(lo.tolist()), tuple(hi.tolist())
        data.size = tuple(_np.maximum(hi - lo, 1).tolist())
        data.lod_used = 0
        return False
    except (OSError, ValueError, IndexError, TypeError, struct.error):
        return True


class AssetMeshCache:
    """Process-wide bounded LRU cache of extracted `PropAsset`s keyed safely by catalog instance."""

    def __init__(self, max_entries: int = 2048) -> None:
        self._max_entries = max_entries
        self._store: OrderedDict[tuple[int, int, tuple[str, ...], str, int, int], PropAsset] = OrderedDict()
        self._catalog_refs: dict[int, weakref.ref[AssetCatalog]] = {}

    def _catalog_key(self, catalog: AssetCatalog) -> tuple[int, int, tuple[str, ...]]:
        cid = id(catalog)
        ref = self._catalog_refs.get(cid)
        if ref is None or ref() is not catalog:
            # Evict any stale entries from a previous catalog that happened to share `cid`
            if cid in self._catalog_refs:
                stale = [k for k in self._store if k[0] == cid]
                for k in stale:
                    del self._store[k]
            try:
                self._catalog_refs[cid] = weakref.ref(catalog)
            except TypeError:
                pass
        return (cid, len(catalog), tuple(catalog.sources))

    def get_prop_asset(
        self,
        catalog: AssetCatalog | None,
        model_path: str,
        *,
        preferred_lod: int = 2,
        max_triangles: int = 2000,
    ) -> tuple[PropAsset, bool]:
        """Return `(PropAsset, cache_hit)` for `model_path`."""
        norm = normalize_model_path(model_path)
        cat_name, mount_expected, cover_kw = classify_prop_model(norm)

        if catalog is None:
            return (
                PropAsset(
                    model_path=norm,
                    mesh_status="fallback_box",
                    local_mins=(-16.0, -16.0, 0.0),
                    local_maxs=(16.0, 16.0, 32.0),
                    local_size=(32.0, 32.0, 32.0),
                    verts=[],
                    tris=[],
                    total_area_local=0.0,
                    lod_used=-1,
                    has_phy=None,
                    phy_hull_count=0,
                    category=cat_name,
                    mount_expected=mount_expected,
                    cover_keyword=cover_kw,
                ),
                False,
            )

        ck = self._catalog_key(catalog)
        full_key = (ck[0], ck[1], ck[2], norm, preferred_lod, max_triangles)
        cached = self._store.get(full_key)
        if cached is not None:
            self._store.move_to_end(full_key)
            return cached, True

        mdl_data = extract_mdl_mesh(
            catalog,
            norm,
            preferred_lod=preferred_lod,
            max_triangles=max_triangles,
        )

        # Check companion `.phy` physics collision file
        has_phy: bool | None = None
        phy_hulls = 0
        if mdl_data is not None:
            stem = norm.removesuffix(".mdl")
            phy_entry = catalog.get(f"{stem}.phy")
            if phy_entry is not None:
                try:
                    phy_hulls = count_phy_convex_hulls(phy_entry.read_bytes())
                    has_phy = phy_hulls > 0
                except OSError:
                    has_phy = False
                    phy_hulls = 0
            else:
                has_phy = False

        if mdl_data is None:
            asset = PropAsset(
                model_path=norm,
                mesh_status="fallback_box",
                local_mins=(-16.0, -16.0, 0.0),
                local_maxs=(16.0, 16.0, 32.0),
                local_size=(32.0, 32.0, 32.0),
                verts=[],
                tris=[],
                total_area_local=0.0,
                lod_used=-1,
                has_phy=None,
                phy_hull_count=0,
                category=cat_name,
                mount_expected=mount_expected,
                cover_keyword=cover_kw,
            )
        elif mdl_data.has_mesh and mdl_data.indices:
            pose_fallback = _initial_pose(catalog, norm, mdl_data)
            verts, tris, total_area = _compute_mesh_verts_tris_area(mdl_data.positions, mdl_data.indices)
            if tris:
                asset = PropAsset(
                    pose_fallback=pose_fallback,
                    model_path=norm,
                    mesh_status="mesh",
                    local_mins=mdl_data.mins,
                    local_maxs=mdl_data.maxs,
                    local_size=mdl_data.size,
                    verts=verts,
                    tris=tris,
                    total_area_local=total_area,
                    lod_used=mdl_data.lod_used,
                    has_phy=has_phy,
                    phy_hull_count=phy_hulls,
                    category=cat_name,
                    mount_expected=mount_expected,
                    cover_keyword=cover_kw,
                )
            else:
                asset = PropAsset(
                    model_path=norm,
                    mesh_status="mdl_bbox",
                    local_mins=mdl_data.mins,
                    local_maxs=mdl_data.maxs,
                    local_size=mdl_data.size,
                    verts=[],
                    tris=[],
                    total_area_local=0.0,
                    lod_used=-1,
                    has_phy=has_phy,
                    phy_hull_count=phy_hulls,
                    category=cat_name,
                    mount_expected=mount_expected,
                    cover_keyword=cover_kw,
                )
        else:
            asset = PropAsset(
                model_path=norm,
                mesh_status="mdl_bbox",
                local_mins=mdl_data.mins,
                local_maxs=mdl_data.maxs,
                local_size=mdl_data.size,
                verts=[],
                tris=[],
                total_area_local=0.0,
                lod_used=-1,
                has_phy=has_phy,
                phy_hull_count=phy_hulls,
                category=cat_name,
                mount_expected=mount_expected,
                cover_keyword=cover_kw,
            )

        self._store[full_key] = asset
        if len(self._store) > self._max_entries:
            self._store.popitem(last=False)
        return asset, False

    def clear(self) -> None:
        self._store.clear()
        self._catalog_refs.clear()


# Module-level default cache shared across calls for fast warm audit runs
DEFAULT_ASSET_CACHE = AssetMeshCache()
