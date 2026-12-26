"""Pure-Python Valve Source `.mdl` + `.vvd` + `.dx90.vtx` 3D triangle mesh extractor.

Extracts real 3D geometry (positions, normals, triangle indices, and Hammer bounding box)
directly from mounted TF2/HL2/custom VPKs via `AssetCatalog` with zero external dependencies.
Used by the `#12` previewer to render actual TF2 prop silhouettes and switch cleanly
between `3D Mesh` and `Bounding Box` display modes.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field
from typing import Any

from tf2_forge.assets import AssetCatalog

_LOG = logging.getLogger(__name__)

_VVD_HEADER_STRUCT = struct.Struct("<4siii8iiiii")  # 64 bytes
_VVD_FIXUP_STRUCT = struct.Struct("<iii")  # 12 bytes
_VVD_VERTEX_SIZE = 48
_VVD_POS_NORM_UV_STRUCT = struct.Struct("<16x3f3f2f")  # skips 16-byte boneweight, reads pos + normal + uv

_VTX_HEADER_STRUCT = struct.Struct("<iiHHi5i")  # 36 bytes
_VTX_BODYPART_STRUCT = struct.Struct("<ii")  # 8 bytes
_VTX_MODEL_STRUCT = struct.Struct("<ii")  # 8 bytes
_VTX_LOD_STRUCT = struct.Struct("<iif")  # 12 bytes
_VTX_MESH_STRUCT = struct.Struct("<iiB")  # 9 bytes
_VTX_STRIPGROUP_STRUCT = struct.Struct("<iiiiiiB")  # 25 bytes
_VTX_STRIP_STRUCT = struct.Struct("<iiiihBii")  # 27 bytes
_VTX_VERT_STRUCT = struct.Struct("<3BBH3B")  # 9 bytes


@dataclass(slots=True)
class MdlMeshData:
    """Compact WebGL-ready 3D mesh extracted from a Source `.mdl`/`.vvd`/`.dx90.vtx` triad."""

    model_path: str
    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]
    size: tuple[float, float, float]
    positions: list[float]  # flat [x0, y0, z0, ...]
    normals: list[float]  # flat [nx0, ny0, nz0, ...]
    indices: list[int]  # flat triangle indices [i0, i1, i2, ...]
    vertex_count: int
    triangle_count: int
    lod_used: int
    has_mesh: bool
    uvs: list[float] = field(default_factory=list)
    submeshes: list[dict[str, Any]] = field(default_factory=list)
    source_vert_indices: list[int] = field(default_factory=list)
    source: str | None = None
    unposed_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "mins": [round(v, 2) for v in self.mins],
            "maxs": [round(v, 2) for v in self.maxs],
            "size": [round(v, 2) for v in self.size],
            "positions": self.positions,
            "normals": self.normals,
            "uvs": self.uvs,
            "indices": self.indices,
            "submeshes": self.submeshes,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "lod_used": self.lod_used,
            "has_mesh": self.has_mesh,
            "source": self.source,
        }


def _read_cstr(buf: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    end = buf.find(b"\x00", offset)
    if end < 0:
        end = min(len(buf), offset + 256)
    return buf[offset:end].decode("utf-8", errors="replace")


def _parse_mdl_materials(mdl_bytes: bytes, catalog: AssetCatalog | None = None) -> list[str]:
    """Resolve `.mdl` material table entries against `cdmaterials` search directories."""
    if len(mdl_bytes) < 220 or mdl_bytes[:4] != b"IDST":
        return []
    num_tex, tex_idx, num_cdtex, cdtex_idx = struct.unpack_from("<iiii", mdl_bytes, 204)
    if num_tex <= 0 or tex_idx <= 0 or tex_idx >= len(mdl_bytes):
        return []

    cd_dirs: list[str] = []
    if num_cdtex > 0 and cdtex_idx > 0 and cdtex_idx + num_cdtex * 4 <= len(mdl_bytes):
        for i in range(min(num_cdtex, 32)):
            s_off = struct.unpack_from("<i", mdl_bytes, cdtex_idx + i * 4)[0]
            d = _read_cstr(mdl_bytes, s_off).replace("\\", "/").strip("/")
            cd_dirs.append(d)
    if not cd_dirs:
        cd_dirs.append("")

    resolved: list[str] = []
    for i in range(min(num_tex, 64)):
        t_off = tex_idx + i * 64  # mstudiotexture_t is 64 bytes
        if t_off + 4 > len(mdl_bytes):
            break
        name_rel = struct.unpack_from("<i", mdl_bytes, t_off)[0]
        mat_name = _read_cstr(mdl_bytes, t_off + name_rel).replace("\\", "/").strip("/")
        chosen = ""
        if mat_name:
            for d in cd_dirs:
                cand = f"{d}/{mat_name}".strip("/") if d else mat_name
                if catalog is None or catalog.get(cand) is not None:
                    chosen = cand.upper()
                    break
            if not chosen:
                chosen = (f"{cd_dirs[0]}/{mat_name}".strip("/") if cd_dirs[0] else mat_name).upper()
        resolved.append(chosen)
    return resolved


def _parse_mdl_header_and_meshes(mdl_bytes: bytes) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    list[list[tuple[int, list[tuple[int, int, tuple[int, ...]]]]]],
]:
    """Read `.mdl` bbox + bodypart -> model -> `(model_base_vert, [(mesh_vert_offset, mat_idx, lod_vert_counts)])`."""
    if len(mdl_bytes) < 240 or mdl_bytes[:4] != b"IDST":
        raise ValueError("Invalid MDL header (expected IDST).")

    # hull_min (104), hull_max (116), view_bbmin (128), view_bbmax (140)
    hull_min = struct.unpack_from("<3f", mdl_bytes, 104)
    hull_max = struct.unpack_from("<3f", mdl_bytes, 116)
    view_min = struct.unpack_from("<3f", mdl_bytes, 128)
    view_max = struct.unpack_from("<3f", mdl_bytes, 140)

    def _span(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return abs(b[0] - a[0]) + abs(b[1] - a[1]) + abs(b[2] - a[2])

    mins, maxs = (view_min, view_max) if _span(view_min, view_max) > _span(hull_min, hull_max) else (hull_min, hull_max)
    if _span(mins, maxs) < 1e-3:
        mins, maxs = (-16.0, -16.0, 0.0), (16.0, 16.0, 32.0)

    num_bodyparts, bodypart_index = struct.unpack_from("<ii", mdl_bytes, 232)
    bodyparts: list[list[tuple[int, list[tuple[int, int, tuple[int, ...]]]]]] = []

    if num_bodyparts <= 0 or bodypart_index <= 0 or bodypart_index >= len(mdl_bytes):
        return mins, maxs, bodyparts

    for bp_i in range(min(num_bodyparts, 64)):
        bp_off = bodypart_index + bp_i * 16
        if bp_off + 16 > len(mdl_bytes):
            break
        _name_idx, num_models, _base, model_index = struct.unpack_from("<iiii", mdl_bytes, bp_off)
        models_out: list[tuple[int, list[tuple[int, int, tuple[int, ...]]]]] = []
        for m_i in range(min(num_models, 64)):
            m_off = bp_off + model_index + m_i * 148
            if m_off < 0 or m_off + 92 > len(mdl_bytes):
                break
            # mstudiomodel_t: 64s name, i type, f radius, i nummeshes, i meshindex, i numverts, i vertindex
            num_meshes, mesh_index, _num_verts, vert_index = struct.unpack_from("<iiii", mdl_bytes, m_off + 72)
            base_vert = vert_index // _VVD_VERTEX_SIZE if vert_index >= 0 else 0
            mesh_info: list[tuple[int, int, tuple[int, ...]]] = []
            for mesh_i in range(min(num_meshes, 128)):
                me_off = m_off + mesh_index + mesh_i * 116
                if me_off < 0 or me_off + 16 > len(mdl_bytes):
                    break
                mat_idx, _mi, m_num_verts, m_vert_offset = struct.unpack_from("<iiii", mdl_bytes, me_off)
                if me_off + 84 <= len(mdl_bytes):
                    lod_counts = struct.unpack_from("<8i", mdl_bytes, me_off + 52)
                else:
                    lod_counts = (max(0, m_num_verts),) + (0,) * 7
                mesh_info.append((m_vert_offset, mat_idx, lod_counts))
            models_out.append((base_vert, mesh_info))
        bodyparts.append(models_out)

    return mins, maxs, bodyparts


def _vvd_fixup_info(vvd_bytes: bytes) -> tuple[bool, int]:
    """Return `(has_fixups, num_lods)` from a VVD header."""
    if len(vvd_bytes) < _VVD_HEADER_STRUCT.size:
        return False, 1
    fields = _VVD_HEADER_STRUCT.unpack_from(vvd_bytes, 0)
    if fields[0] != b"IDSV":
        return False, 1
    num_lods = max(1, min(fields[3], 8))
    num_fixups = fields[12]
    fixup_start = fields[13]
    has_fixups = num_fixups > 0 and 0 < fixup_start < len(vvd_bytes)
    return has_fixups, num_lods


def _parse_vvd_vertices(vvd_bytes: bytes, target_lod: int) -> list[tuple[float, float, float, float, float, float, float, float]]:
    """Decode VVD vertex positions, normals & UVs for `target_lod`, applying fixup tables when present."""
    if len(vvd_bytes) < _VVD_HEADER_STRUCT.size:
        raise ValueError("Truncated VVD file.")
    fields = _VVD_HEADER_STRUCT.unpack_from(vvd_bytes, 0)
    magic = fields[0]
    if magic != b"IDSV":
        raise ValueError(f"Invalid VVD magic: {magic!r}")
    num_lods = max(1, min(fields[3], 8))
    lod = max(0, min(target_lod, num_lods - 1))
    num_lod_verts = fields[4 + lod]
    num_fixups = fields[12]
    fixup_start = fields[13]
    vert_start = fields[14]

    if vert_start < 0 or vert_start >= len(vvd_bytes):
        return []
    total_raw_verts = (len(vvd_bytes) - vert_start) // _VVD_VERTEX_SIZE
    if total_raw_verts == 0:
        return []

    def _read_vert(raw_idx: int) -> tuple[float, float, float, float, float, float, float, float]:
        off = vert_start + raw_idx * _VVD_VERTEX_SIZE
        return _VVD_POS_NORM_UV_STRUCT.unpack_from(vvd_bytes, off)

    if num_fixups > 0 and 0 < fixup_start < len(vvd_bytes):
        verts: list[tuple[float, float, float, float, float, float, float, float]] = []
        for fi in range(num_fixups):
            foff = fixup_start + fi * _VVD_FIXUP_STRUCT.size
            if foff + _VVD_FIXUP_STRUCT.size > len(vvd_bytes):
                break
            f_lod, src_id, count = _VVD_FIXUP_STRUCT.unpack_from(vvd_bytes, foff)
            if f_lod >= lod:
                end_id = min(src_id + count, total_raw_verts)
                for idx in range(max(0, src_id), end_id):
                    verts.append(_read_vert(idx))
        return verts

    count = max(0, min(num_lod_verts, total_raw_verts))
    return [_read_vert(i) for i in range(count)]


def _extract_vtx_triangles(
    vtx_bytes: bytes,
    mdl_bodyparts: list[list[tuple[int, list[Any]]]],
    mdl_materials: list[str],
    vvd_verts: list[tuple[float, float, float, float, float, float, float, float]],
    target_lod: int,
    max_triangles: int,
    *,
    vvd_has_fixups: bool = False,
    vvd_lod: int | None = None,
) -> tuple[list[float], list[float], list[float], list[int], list[dict[str, Any]]]:
    """Decode `.dx90.vtx` strip groups into compact indexed triangles + UVs + per-material submeshes."""
    if len(vtx_bytes) < _VTX_HEADER_STRUCT.size:
        return [], [], [], [], []
    hdr = _VTX_HEADER_STRUCT.unpack_from(vtx_bytes, 0)
    version = hdr[0]
    if version != 7:
        return [], [], [], [], []
    num_bodyparts = hdr[8]
    bodypart_off = hdr[9]
    if num_bodyparts <= 0 or bodypart_off < 0:
        return [], [], [], [], []

    effective_vvd_lod = target_lod if vvd_lod is None else vvd_lod
    # When VVD uses fixup tables at LOD > 0, `_parse_vvd_vertices` compacts the buffer to
    # `numLODVertexes[lod]` vertices per mesh in `(bodypart, model, mesh)` order. Compute
    # exact compacted per-mesh vertex bases instead of using LOD-0 `model_base_vert + m_vert_off`.
    fixup_mesh_bases: dict[tuple[int, int, int], int] = {}
    if vvd_has_fixups and effective_vvd_lod > 0:
        running_vert = 0
        for bp_idx, bp_models in enumerate(mdl_bodyparts):
            for mod_idx, (_mbv, mod_meshes) in enumerate(bp_models):
                for me_idx, entry in enumerate(mod_meshes):
                    fixup_mesh_bases[(bp_idx, mod_idx, me_idx)] = running_vert
                    if len(entry) >= 3 and 0 <= effective_vvd_lod < len(entry[2]):
                        running_vert += max(0, int(entry[2][effective_vvd_lod]))
        if running_vert <= 0:
            fixup_mesh_bases.clear()

    positions: list[float] = []
    normals: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []
    submeshes: list[dict[str, Any]] = []
    vert_remap: dict[int, int] = {}
    num_vvd = len(vvd_verts)

    def _emit_vert(vvd_idx: int) -> int | None:
        if vvd_idx < 0 or vvd_idx >= num_vvd:
            return None
        existing = vert_remap.get(vvd_idx)
        if existing is not None:
            return existing
        new_idx = len(positions) // 3
        px, py, pz, nx, ny, nz, u, v = vvd_verts[vvd_idx]
        positions.extend((round(px, 2), round(py, 2), round(pz, 2)))
        normals.extend((round(nx, 3), round(ny, 3), round(nz, 3)))
        uvs.extend((round(u, 4), round(v, 4)))
        vert_remap[vvd_idx] = new_idx
        return new_idx

    tri_budget = max(100, max_triangles)

    for bp_i in range(min(num_bodyparts, len(mdl_bodyparts))):
        bp_pos = bodypart_off + bp_i * _VTX_BODYPART_STRUCT.size
        if bp_pos < 0 or bp_pos + _VTX_BODYPART_STRUCT.size > len(vtx_bytes):
            break
        vtx_num_models, vtx_model_off = _VTX_BODYPART_STRUCT.unpack_from(vtx_bytes, bp_pos)
        if vtx_num_models <= 0 or not mdl_bodyparts[bp_i]:
            continue

        # Render model 0 (default bodygroup) for each bodypart.
        m_i = 0
        m_pos = bp_pos + vtx_model_off + m_i * _VTX_MODEL_STRUCT.size
        if m_pos < 0 or m_pos + _VTX_MODEL_STRUCT.size > len(vtx_bytes):
            continue
        vtx_num_lods, vtx_lod_off = _VTX_MODEL_STRUCT.unpack_from(vtx_bytes, m_pos)
        if vtx_num_lods <= 0:
            continue
        lod_i = max(0, min(target_lod, vtx_num_lods - 1))
        if vvd_has_fixups and effective_vvd_lod > 0 and lod_i != effective_vvd_lod:
            return [], [], [], [], []
        lod_pos = m_pos + vtx_lod_off + lod_i * _VTX_LOD_STRUCT.size
        if lod_pos < 0 or lod_pos + _VTX_LOD_STRUCT.size > len(vtx_bytes):
            continue

        num_meshes, mesh_off, _switch_pt = _VTX_LOD_STRUCT.unpack_from(vtx_bytes, lod_pos)
        model_base_vert, mdl_mesh_info = mdl_bodyparts[bp_i][m_i]

        for mesh_i in range(min(num_meshes, len(mdl_mesh_info))):
            mesh_pos = lod_pos + mesh_off + mesh_i * _VTX_MESH_STRUCT.size
            if mesh_pos < 0 or mesh_pos + _VTX_MESH_STRUCT.size > len(vtx_bytes):
                break
            num_sgs, sg_off, _mflags = _VTX_MESH_STRUCT.unpack_from(vtx_bytes, mesh_pos)
            mesh_entry = mdl_mesh_info[mesh_i]
            m_vert_off, mat_idx = mesh_entry[0], mesh_entry[1]
            mesh_vert_base = fixup_mesh_bases.get((bp_i, m_i, mesh_i), model_base_vert + m_vert_off)
            mat_name = mdl_materials[mat_idx] if 0 <= mat_idx < len(mdl_materials) else ""
            sub_start = len(indices)

            for sg_i in range(num_sgs):
                sg_pos = mesh_pos + sg_off + sg_i * _VTX_STRIPGROUP_STRUCT.size
                if sg_pos < 0 or sg_pos + _VTX_STRIPGROUP_STRUCT.size > len(vtx_bytes):
                    break
                sg_num_verts, sg_vert_off, sg_num_idx, sg_idx_off, sg_num_strips, sg_strip_off, _sg_flags = (
                    _VTX_STRIPGROUP_STRUCT.unpack_from(vtx_bytes, sg_pos)
                )
                if sg_num_verts <= 0 or sg_num_idx <= 0 or sg_num_strips <= 0:
                    continue

                v_base = sg_pos + sg_vert_off
                i_base = sg_pos + sg_idx_off
                if (
                    v_base < 0
                    or i_base < 0
                    or v_base + sg_num_verts * _VTX_VERT_STRUCT.size > len(vtx_bytes)
                    or i_base + sg_num_idx * 2 > len(vtx_bytes)
                ):
                    continue

                orig_vert_ids = [
                    struct.unpack_from("<H", vtx_bytes, v_base + vi * _VTX_VERT_STRUCT.size + 4)[0]
                    for vi in range(sg_num_verts)
                ]
                sg_indices = struct.unpack_from(f"<{sg_num_idx}H", vtx_bytes, i_base)

                for st_i in range(sg_num_strips):
                    st_pos = sg_pos + sg_strip_off + st_i * _VTX_STRIP_STRUCT.size
                    if st_pos < 0 or st_pos + _VTX_STRIP_STRUCT.size > len(vtx_bytes):
                        break
                    st_num_idx, st_idx_off, _sv, _svo, _sb, st_flags, _nbsc, _bsco = (
                        _VTX_STRIP_STRUCT.unpack_from(vtx_bytes, st_pos)
                    )
                    if st_num_idx < 3 or st_idx_off < 0 or st_idx_off + st_num_idx > sg_num_idx:
                        continue

                    if st_flags & 0x01:  # STRIP_IS_TRILIST
                        for k in range(0, st_num_idx - 2, 3):
                            if len(indices) // 3 >= tri_budget:
                                if len(indices) > sub_start:
                                    submeshes.append({"material": mat_name, "start": sub_start, "count": len(indices) - sub_start})
                                return positions, normals, uvs, indices, submeshes
                            i0 = sg_indices[st_idx_off + k]
                            i1 = sg_indices[st_idx_off + k + 1]
                            i2 = sg_indices[st_idx_off + k + 2]
                            if i0 >= sg_num_verts or i1 >= sg_num_verts or i2 >= sg_num_verts:
                                continue
                            a = _emit_vert(mesh_vert_base + orig_vert_ids[i0])
                            b = _emit_vert(mesh_vert_base + orig_vert_ids[i1])
                            c = _emit_vert(mesh_vert_base + orig_vert_ids[i2])
                            if a is not None and b is not None and c is not None and a != b and b != c and a != c:
                                indices.extend((a, b, c))
                    elif st_flags & 0x02:  # STRIP_IS_TRISTRIP
                        for k in range(st_num_idx - 2):
                            if len(indices) // 3 >= tri_budget:
                                if len(indices) > sub_start:
                                    submeshes.append({"material": mat_name, "start": sub_start, "count": len(indices) - sub_start})
                                return positions, normals, uvs, indices, submeshes
                            i0 = sg_indices[st_idx_off + k]
                            i1 = sg_indices[st_idx_off + k + 1]
                            i2 = sg_indices[st_idx_off + k + 2]
                            if k % 2 == 1:
                                i1, i2 = i2, i1
                            if i0 >= sg_num_verts or i1 >= sg_num_verts or i2 >= sg_num_verts:
                                continue
                            a = _emit_vert(mesh_vert_base + orig_vert_ids[i0])
                            b = _emit_vert(mesh_vert_base + orig_vert_ids[i1])
                            c = _emit_vert(mesh_vert_base + orig_vert_ids[i2])
                            if a is not None and b is not None and c is not None and a != b and b != c and a != c:
                                indices.extend((a, b, c))

            if len(indices) > sub_start:
                submeshes.append({"material": mat_name, "start": sub_start, "count": len(indices) - sub_start})

    return positions, normals, uvs, indices, submeshes


class _CatalogStudioFS:
    """Minimal adapter allowing `tf2_forge.studio.mdl.MDL` to read directly from `AssetCatalog`."""

    def __init__(self, catalog: AssetCatalog) -> None:
        self._catalog = catalog

    def __contains__(self, path: str) -> bool:
        return self._catalog.get(path) is not None

    def read(self, path: str) -> bytes:
        entry = self._catalog.get(path)
        if entry is None:
            raise FileNotFoundError(path)
        return entry.read_bytes()


def _extract_via_studio_mdl(
    catalog: AssetCatalog,
    norm: str,
    source: str | None,
    *,
    skin: int = 0,
    body: int = 0,
    posed: bool = True,
    max_triangles: int = 12000,
) -> MdlMeshData | None:
    """Use `studio.mdl.MDL` (exact idle bone pose, skin family, bodygroup) when `[studio]` is installed."""
    try:
        from tf2_forge.studio.mdl import MDL
    except ImportError:
        return None

    try:
        fs = _CatalogStudioFS(catalog)
        mdl = MDL(fs, norm)
        P, N, UV, groups = mdl.mesh(body=body, posed=posed)
        mat_paths = mdl.material_paths(skin=skin)
    except (OSError, ValueError, KeyError, IndexError, struct.error, FileNotFoundError) as exc:
        _LOG.warning(
            "studio.mdl extraction failed for %s (skin=%d body=%d): %s; falling back to unposed extractor",
            norm,
            skin,
            body,
            exc,
        )
        return None

    if not groups or len(P) == 0:
        return None

    positions: list[float] = []
    normals: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []
    submeshes: list[dict[str, Any]] = []
    vert_remap: dict[int, int] = {}
    source_vert_indices: list[int] = []
    tri_budget = max(1, max_triangles)

    for skinref, tri_arr in groups:
        raw_mat = mat_paths[skinref] if 0 <= skinref < len(mat_paths) else None
        if raw_mat:
            mat_name = raw_mat.replace("\\", "/")
            if mat_name.lower().startswith("materials/"):
                mat_name = mat_name[len("materials/") :]
            if mat_name.lower().endswith(".vmt"):
                mat_name = mat_name[:-4]
            mat_name = mat_name.upper()
        else:
            mat_name = ""

        sub_start = len(indices)
        tris = tri_arr.tolist()
        for a_i, b_i, c_i in tris:
            if len(indices) // 3 >= tri_budget:
                break
            if a_i == b_i or b_i == c_i or a_i == c_i:
                continue
            if a_i >= len(P) or b_i >= len(P) or c_i >= len(P):
                continue
            remapped = []
            for vi in (int(a_i), int(b_i), int(c_i)):
                dst = vert_remap.get(vi)
                if dst is None:
                    dst = len(positions) // 3
                    vert_remap[vi] = dst
                    source_vert_indices.append(vi)
                    px, py, pz = P[vi]
                    nx, ny, nz = N[vi]
                    u, v = UV[vi]
                    positions.extend((round(float(px), 2), round(float(py), 2), round(float(pz), 2)))
                    normals.extend((round(float(nx), 3), round(float(ny), 3), round(float(nz), 3)))
                    uvs.extend((round(float(u), 4), round(float(v), 4)))
                remapped.append(dst)
            indices.extend(remapped)
        if len(indices) > sub_start:
            submeshes.append({"material": mat_name, "start": sub_start, "count": len(indices) - sub_start})
        if len(indices) // 3 >= tri_budget:
            break

    if len(indices) < 3:
        return None
    xs = positions[0::3]
    ys = positions[1::3]
    zs = positions[2::3]
    mesh_mins = (min(xs), min(ys), min(zs))
    mesh_maxs = (max(xs), max(ys), max(zs))
    mesh_size = (
        max(1.0, mesh_maxs[0] - mesh_mins[0]),
        max(1.0, mesh_maxs[1] - mesh_mins[1]),
        max(1.0, mesh_maxs[2] - mesh_mins[2]),
    )
    return MdlMeshData(
        model_path=norm,
        mins=mesh_mins,
        maxs=mesh_maxs,
        size=mesh_size,
        positions=positions,
        normals=normals,
        uvs=uvs,
        indices=indices,
        submeshes=submeshes,
        source_vert_indices=source_vert_indices,
        vertex_count=len(positions) // 3,
        triangle_count=len(indices) // 3,
        lod_used=0,
        has_mesh=True,
        source=source,
    )


def extract_mdl_mesh(
    catalog: AssetCatalog,
    model_path: str,
    *,
    preferred_lod: int = 1,
    max_triangles: int = 8000,
    skin: int = 0,
    body: int = 0,
    posed: bool = True,
) -> MdlMeshData | None:
    """Extract a 3D WebGL mesh (or `.mdl` bbox fallback) for `model_path` from `AssetCatalog`.

    When `[studio]` (`numpy`) is installed, delegates to `tf2_forge.studio.mdl.MDL` so idle bone
    posing (e.g. `resupply_locker.mdl`, `bomb_cart.mdl`, pickups), skins, and bodygroups match
    `maps review` and live TF2 exactly; falls back to pure-Python extraction otherwise.
    """
    norm = model_path.replace("\\", "/").strip().lstrip("/").lower()
    if not norm.endswith(".mdl"):
        norm += ".mdl"
    mdl_entry = catalog.get(norm)
    if mdl_entry is None:
        return None

    studio_mesh = _extract_via_studio_mdl(
        catalog,
        norm,
        mdl_entry.source,
        skin=skin,
        body=body,
        posed=posed,
        max_triangles=max(max_triangles, 12000),
    )
    if studio_mesh is not None:
        studio_mesh.model_path = mdl_entry.path
        return studio_mesh

    try:
        mdl_bytes = mdl_entry.read_bytes()
        mins, maxs, bodyparts = _parse_mdl_header_and_meshes(mdl_bytes)
        mdl_materials = _parse_mdl_materials(mdl_bytes, catalog=catalog)
    except (OSError, ValueError, struct.error):
        return None

    size = (max(1.0, maxs[0] - mins[0]), max(1.0, maxs[1] - mins[1]), max(1.0, maxs[2] - mins[2]))
    stem = norm[:-4]
    vvd_entry = catalog.get(f"{stem}.vvd")
    vtx_entry = catalog.get(f"{stem}.dx90.vtx") or catalog.get(f"{stem}.dx80.vtx") or catalog.get(f"{stem}.sw.vtx")

    if vvd_entry is not None and vtx_entry is not None and bodyparts:
        try:
            vvd_bytes = vvd_entry.read_bytes()
            vtx_bytes = vtx_entry.read_bytes()
            # Choose LOD: prefer `preferred_lod` if it exists and yields geometry, else LOD 0.
            has_fixups, vvd_num_lods = _vvd_fixup_info(vvd_bytes)
            lod_candidates = (preferred_lod, 0) if preferred_lod > 0 else (0,)
            for lod_try in lod_candidates:
                vvd_lod = max(0, min(lod_try, vvd_num_lods - 1))
                verts = _parse_vvd_vertices(vvd_bytes, vvd_lod)
                if not verts:
                    continue
                pos_arr, norm_arr, uv_arr, idx_arr, submeshes = _extract_vtx_triangles(
                    vtx_bytes,
                    bodyparts,
                    mdl_materials,
                    verts,
                    lod_try,
                    max_triangles=max_triangles,
                    vvd_has_fixups=has_fixups,
                    vvd_lod=vvd_lod,
                )
                if len(idx_arr) >= 3:
                    # Recompute exact tight bbox from actual mesh vertices when valid
                    xs = pos_arr[0::3]
                    ys = pos_arr[1::3]
                    zs = pos_arr[2::3]
                    mesh_mins = (min(xs), min(ys), min(zs))
                    mesh_maxs = (max(xs), max(ys), max(zs))
                    mesh_size = (
                        max(1.0, mesh_maxs[0] - mesh_mins[0]),
                        max(1.0, mesh_maxs[1] - mesh_mins[1]),
                        max(1.0, mesh_maxs[2] - mesh_mins[2]),
                    )
                    return MdlMeshData(
                        model_path=mdl_entry.path,
                        mins=mesh_mins,
                        maxs=mesh_maxs,
                        size=mesh_size,
                        positions=pos_arr,
                        normals=norm_arr,
                        uvs=uv_arr,
                        indices=idx_arr,
                        submeshes=submeshes,
                        vertex_count=len(pos_arr) // 3,
                        triangle_count=len(idx_arr) // 3,
                        lod_used=lod_try,
                        has_mesh=True,
                        source=mdl_entry.source,
                        unposed_fallback=True,
                    )
        except (OSError, ValueError, struct.error):
            pass

    return MdlMeshData(
        model_path=mdl_entry.path,
        mins=mins,
        maxs=maxs,
        size=size,
        positions=[],
        normals=[],
        indices=[],
        vertex_count=0,
        triangle_count=0,
        lod_used=-1,
        has_mesh=False,
        source=mdl_entry.source,
    )
