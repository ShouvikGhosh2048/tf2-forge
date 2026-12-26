"""Comprehensive unit, geometry edge-case, negative-control, and timing tests for geometry auditing."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from tf2_forge.assets import AssetCatalog, AssetEntry, classify_extension
from tf2_forge.audit.geo_assets import AssetMeshCache
from tf2_forge.audit.geometry import audit_geometry
from tf2_forge.config import find_tf2_install
from tf2_forge.maps.builder import MapBuilder, load_map_script
from tf2_forge.maps.vmf import Brush, Entity, Vec3

# ---------------------------------------------------------------------------
# Synthetic Valve Source `.mdl` / `.vvd` / `.dx90.vtx` / `.phy` Builders
# ---------------------------------------------------------------------------


def _box_mesh(mins: Vec3, maxs: Vec3) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    """Build a closed outward-wound 12-triangle box mesh."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    verts: list[Vec3] = [
        (x0, y0, z0),  # 0
        (x1, y0, z0),  # 1
        (x1, y1, z0),  # 2
        (x0, y1, z0),  # 3
        (x0, y0, z1),  # 4
        (x1, y0, z1),  # 5
        (x1, y1, z1),  # 6
        (x0, y1, z1),  # 7
    ]
    tris: list[tuple[int, int, int]] = [
        (0, 2, 1),
        (0, 3, 2),  # bottom (-Z)
        (4, 5, 6),
        (4, 6, 7),  # top (+Z)
        (0, 1, 5),
        (0, 5, 4),  # south (-Y)
        (2, 3, 7),
        (2, 7, 6),  # north (+Y)
        (0, 4, 7),
        (0, 7, 3),  # west (-X)
        (1, 2, 6),
        (1, 6, 5),  # east (+X)
    ]
    return verts, tris


def _combine_meshes(
    parts: list[tuple[list[Vec3], list[tuple[int, int, int]]]],
) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    verts: list[Vec3] = []
    tris: list[tuple[int, int, int]] = []
    for pv, pt in parts:
        base = len(verts)
        verts.extend(pv)
        for i0, i1, i2 in pt:
            tris.append((base + i0, base + i1, base + i2))
    return verts, tris


def _l_shape_mesh() -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    """Build a concave L-shaped mesh inside `[0..128] x [0..128] x [0..64]` leaving `[40..128] x [40..128]` empty."""
    leg_x = _box_mesh((0.0, 0.0, 0.0), (128.0, 32.0, 64.0))
    leg_y = _box_mesh((0.0, 32.0, 0.0), (32.0, 128.0, 64.0))
    return _combine_meshes([leg_x, leg_y])


def _build_mdl_bytes(
    mins: Vec3,
    maxs: Vec3,
    num_verts: int,
    *,
    has_bodypart: bool = True,
) -> bytes:
    """Build a minimal valid Valve StudioModel (`IDST`) `.mdl` binary compatible with `extract_mdl_mesh`."""
    buf = bytearray(512)
    buf[0:4] = b"IDST"
    struct.pack_into("<i", buf, 4, 48)  # version
    # hull_min (104), hull_max (116), view_bbmin (128), view_bbmax (140)
    struct.pack_into("<3f", buf, 104, *mins)
    struct.pack_into("<3f", buf, 116, *maxs)
    struct.pack_into("<3f", buf, 128, *mins)
    struct.pack_into("<3f", buf, 140, *maxs)

    if has_bodypart:
        bp_off = 256
        model_off = 272  # rel to bp_off = +16
        mesh_off = 420  # rel to model_off = +148 (fits inside 512+?) -> expand buf
        buf.extend(b"\x00" * 256)
        struct.pack_into("<ii", buf, 232, 1, bp_off)  # num_bodyparts=1, bodypart_index=256
        # mstudiobodyparts_t (16 bytes): name_idx, num_models, base, model_index
        struct.pack_into("<iiii", buf, bp_off, 0, 1, 1, model_off - bp_off)
        # mstudiomodel_t at model_off: +72 has num_meshes, mesh_index, num_verts, vert_index
        struct.pack_into("<iiii", buf, model_off + 72, 1, mesh_off - model_off, num_verts, 0)
        # mstudiomesh_t at mesh_off: mat_idx, model_idx, num_verts, vert_offset; +52 has 8 lod counts
        struct.pack_into("<iiii", buf, mesh_off, 0, 0, num_verts, 0)
        struct.pack_into("<8i", buf, mesh_off + 52, num_verts, 0, 0, 0, 0, 0, 0, 0)
    return bytes(buf)


def _build_vvd_bytes(verts: list[Vec3]) -> bytes:
    """Build a minimal valid Valve `.vvd` (`IDSV`) vertex buffer with 1 LOD and zero fixups."""
    n = len(verts)
    hdr_size = 64
    buf = bytearray()
    # _VVD_HEADER_STRUCT: <4siii8iiiii (magic, ver, checksum, num_lods, 8x num_lod_verts, num_fixups, fixup_off, vert_off, tang_off)
    buf.extend(
        struct.pack(
            "<4siii8iiiii",
            b"IDSV",
            4,
            0,
            1,
            n,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            hdr_size,
            0,
        )
    )
    for vx, vy, vz in verts:
        # 16 bytes boneweights + 3f pos + 3f normal + 2f uv = 48 bytes
        buf.extend(struct.pack("<16x3f3f2f", vx, vy, vz, 0.0, 0.0, 1.0, 0.0, 0.0))
    return bytes(buf)


def _build_vtx_bytes(num_verts: int, tris: list[tuple[int, int, int]]) -> bytes:
    """Build a minimal valid Valve `.dx90.vtx` (v7) trilist binary for 1 bodypart/model/LOD/mesh."""
    indices: list[int] = []
    for i0, i1, i2 in tris:
        indices.extend((i0, i1, i2))
    num_idx = len(indices)

    vtx = bytearray()
    # Header (36 bytes): version=7, bodyparts=1 at offset 36
    vtx.extend(struct.pack("<iiHHi5i", 7, 0, 0, 0, 1, 0, 1, 0, 1, 36))
    # Bodypart at 36 (8 bytes): 1 model at rel +8 -> 44
    vtx.extend(struct.pack("<ii", 1, 8))
    # Model at 44 (8 bytes): 1 LOD at rel +8 -> 52
    vtx.extend(struct.pack("<ii", 1, 8))
    # LOD 0 at 52 (12 bytes): 1 mesh at rel +12 -> 64
    vtx.extend(struct.pack("<iif", 1, 12, 0.0))
    # Mesh 0 at 64 (9 bytes): 1 stripgroup at rel +9 -> 73
    vtx.extend(struct.pack("<iiB", 1, 9, 0))
    # StripGroup at 73 (25 bytes):
    vert_rel = 25
    idx_rel = vert_rel + num_verts * 9
    strip_rel = idx_rel + num_idx * 2
    vtx.extend(struct.pack("<iiiiiiB", num_verts, vert_rel, num_idx, idx_rel, 1, strip_rel, 0))
    for vi in range(num_verts):
        vtx.extend(struct.pack("<3BBH3B", 0, 0, 0, 1, vi, 0, 0, 0))
    if indices:
        vtx.extend(struct.pack(f"<{num_idx}H", *indices))
    # Strip (27 bytes): STRIP_IS_TRILIST (0x01)
    vtx.extend(struct.pack("<iiiihBii", num_idx, 0, num_verts, 0, 1, 0x01, 0, 0))
    return bytes(vtx)


def _build_minimal_phy_bytes() -> bytes:
    """Build a minimal valid Source `.phy` file with 1 solid & 1 IVP compact ledge."""
    buf = bytearray(16 + 4 + 28 + 36 + 8 + 16)
    # phyheader_t: size=16, id=0, solidCount=1, checkSum=0
    struct.pack_into("<4i", buf, 0, 16, 0, 1, 0)
    # base = 16 + 4 + 28 = 48; root_rel at base + 32 = 80 -> points to 84 (+36 from base)
    base = 48
    struct.pack_into("<i", buf, base + 32, 36)
    # Leaf node at 84: right_off=0, ledge_off=8 -> points to 92 (16 bytes remaining)
    struct.pack_into("<ii", buf, 84, 0, 8)
    return bytes(buf)


def _make_catalog_with_models(
    tmp_dir: Path,
    specs: dict[str, dict],
) -> AssetCatalog:
    """Create a real `AssetCatalog` backed by synthetic `.mdl`/`.vvd`/`.dx90.vtx`/`.phy` files on disk."""
    entries: dict[str, AssetEntry] = {}

    def _add_file(rel: str, data: bytes) -> None:
        p = tmp_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        ext = p.suffix.lstrip(".").lower()
        entries[rel.lower()] = AssetEntry(
            path=rel,
            extension=ext,
            kind=classify_extension(ext),
            source="test_synth",
            size=len(data),
            disk_path=p,
        )

    for model_path, spec in specs.items():
        norm = model_path.replace("\\", "/").lstrip("/").lower()
        stem = norm.removesuffix(".mdl")
        verts: list[Vec3] = spec.get("verts", [])
        tris: list[tuple[int, int, int]] = spec.get("tris", [])
        include_mesh = spec.get("include_mesh", True) and bool(verts and tris)
        if "mins" in spec and "maxs" in spec:
            mins, maxs = spec["mins"], spec["maxs"]
        elif verts:
            mins = (min(v[0] for v in verts), min(v[1] for v in verts), min(v[2] for v in verts))
            maxs = (max(v[0] for v in verts), max(v[1] for v in verts), max(v[2] for v in verts))
        else:
            mins, maxs = (-16.0, -16.0, 0.0), (16.0, 16.0, 32.0)

        _add_file(f"{stem}.mdl", _build_mdl_bytes(mins, maxs, len(verts), has_bodypart=include_mesh))
        if include_mesh:
            _add_file(f"{stem}.vvd", _build_vvd_bytes(verts))
            _add_file(f"{stem}.dx90.vtx", _build_vtx_bytes(len(verts), tris))
        if spec.get("has_phy", False):
            _add_file(f"{stem}.phy", _build_minimal_phy_bytes())

    return AssetCatalog(entries=entries, sources=["test_synth"])


def _base_room() -> MapBuilder:
    m = MapBuilder()
    m.add_skybox_shell((-1024, -1024, 0), (1024, 1024, 512), floor_material="CONCRETE/CONCRETEFLOOR002")
    m.add_sun()
    m.add_team_spawn("red", (-800, 0, 16))
    m.add_team_spawn("blu", (800, 0, 16))
    return m


# ---------------------------------------------------------------------------
# Unit & Integration Tests
# ---------------------------------------------------------------------------


class TestGeometryAudit(unittest.TestCase):
    def test_prop_prop_disjoint_overlapping_aabbs_diagonal_and_concave_clean(self) -> None:
        """Disjoint rotated diagonal props AND concave L-shape + nested cube (overlapping AABBs & OBBs) must yield ZERO overlaps."""
        bar_v, bar_t = _box_mesh((-80.0, -8.0, 0.0), (80.0, 8.0, 16.0))
        l_v, l_t = _l_shape_mesh()
        cube_v, cube_t = _box_mesh((0.0, 0.0, 0.0), (48.0, 48.0, 48.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {
                    "models/props_test/bar_block.mdl": {"verts": bar_v, "tris": bar_t, "has_phy": True},
                    "models/props_test/l_block.mdl": {"verts": l_v, "tris": l_t, "has_phy": True},
                    "models/props_test/crate_small.mdl": {"verts": cube_v, "tris": cube_t, "has_phy": True},
                },
            )
            m = _base_room()
            # 1) Two parallel 45-degree diagonal bars whose world AABBs heavily overlap, yet OBBs/meshes are disjoint
            m.add_prop("models/props_test/bar_block.mdl", (0, 0, 0), angles=(0, 45, 0), solid=6)
            m.add_prop("models/props_test/bar_block.mdl", (40, -40, 0), angles=(0, 45, 0), solid=6)

            # 2) Concave L-shape at (300, 0, 0) + small crate sitting cleanly inside the empty concave notch
            #    L occupies [300..428]x[0..32] and [300..332]x[32..128]; notch [348..396]x[48..96] is inside L's OBB!
            m.add_prop("models/props_test/l_block.mdl", (300, 0, 0), angles=(0, 0, 0), solid=6)
            m.add_prop("models/props_test/crate_small.mdl", (348, 48, 0), angles=(0, 0, 0), solid=6)

            # 3) Same concave L-shape rotated 35 deg + rotated crate inside its rotated concave notch!
            ang = 35.0
            rad = math.radians(ang)
            ca, sa = math.cos(rad), math.sin(rad)
            lx, ly = 48.0, 48.0
            rx, ry = lx * ca - ly * sa, lx * sa + ly * ca
            m.add_prop("models/props_test/l_block.mdl", (-300, 300, 0), angles=(0, ang, 0), solid=6)
            m.add_prop("models/props_test/crate_small.mdl", (-300 + rx, 300 + ry, 0), angles=(0, ang, 0), solid=6)

            res = audit_geometry(m.build(), cat, _asset_cache=AssetMeshCache())
            overlap_findings = [
                f for f in res["findings"] if f["code"] in ("GEO_PROP_PROP_OVERLAP", "GEO_PROP_PROP_BBOX_APPROX")
            ]
            self.assertEqual(overlap_findings, [], f"Unexpected false overlaps: {overlap_findings}")
            # Confirm the concave L + cube pairs ACTUALLY reached exact narrow-phase mesh testing (not skipped)!
            self.assertGreaterEqual(res["stats"]["prop_prop_pairs_narrow"], 2)

    def test_prop_prop_and_prop_brush_surface_touching_clean(self) -> None:
        """Flush side-by-side, vertically stacked, rotated-face-touching, and floor/wall-touching props must be clean."""
        cube_v, cube_t = _box_mesh((-32.0, -32.0, 0.0), (32.0, 32.0, 64.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {"models/props_test/crate64.mdl": {"verts": cube_v, "tris": cube_t, "has_phy": True}},
            )
            m = _base_room()
            # Flush side-by-side along X: [-32..32] and [32..96]
            m.add_prop("models/props_test/crate64.mdl", (0, 0, 0), solid=6)
            m.add_prop("models/props_test/crate64.mdl", (64, 0, 0), solid=6)
            # Flush stacked vertically: [0..64] and [64..128]
            m.add_prop("models/props_test/crate64.mdl", (0, 0, 64), solid=6)
            # Flush rotated 45 deg side-by-side (distance along rotated +X is exact 64 HU)
            d = 64.0 / math.sqrt(2.0)
            m.add_prop("models/props_test/crate64.mdl", (256, 256, 0), angles=(0, 45, 0), solid=6)
            m.add_prop("models/props_test/crate64.mdl", (256 + d, 256 + d, 0), angles=(0, 45, 0), solid=6)
            # Flush against a vertical solid wall brush at x = -200
            m.add_box((-232, -128, 0), (-200, 128, 192), material="BRICK/BRICKWALL001A", label="touch_wall")
            m.add_prop("models/props_test/crate64.mdl", (-168, 0, 0), solid=6)

            res = audit_geometry(m.build(), cat, _asset_cache=AssetMeshCache())
            self.assertEqual(
                res["findings"], [], f"Expected zero findings for surface-touching controls: {res['findings']}"
            )

    def test_prop_prop_true_rotated_scaled_nonsolid_and_engulfed_intersections(self) -> None:
        """True rotated crossing (solid=0), uniformscale-induced clash, and complete engulfment must all be detected."""
        bar_v, bar_t = _box_mesh((-80.0, -10.0, 0.0), (80.0, 10.0, 20.0))
        big_v, big_t = _box_mesh((-64.0, -64.0, 0.0), (64.0, 64.0, 128.0))
        small_v, small_t = _box_mesh((-16.0, -16.0, 0.0), (16.0, 16.0, 32.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {
                    "models/props_test/solid_bar.mdl": {"verts": bar_v, "tris": bar_t, "has_phy": True},
                    "models/props_test/big_crate.mdl": {"verts": big_v, "tris": big_t, "has_phy": True},
                    "models/props_test/small_crate.mdl": {"verts": small_v, "tris": small_t, "has_phy": True},
                },
            )
            m = _base_room()
            # 1) True X-shaped diagonal intersection with solid=0 (non-solid visuals MUST still be caught!)
            m.add_prop("models/props_test/solid_bar.mdl", (0, 0, 0), angles=(0, 45, 0), solid=0)
            m.add_prop("models/props_test/solid_bar.mdl", (0, 0, 0), angles=(0, -45, 0), solid=0)

            # 2) Scaled prop (`uniformscale=2.0`) reaches out to intersect neighbor at x=300+100
            #    At scale 1.0, small_crate is [-16..16]; at scale 2.0 it is [-32..32], overlapping neighbor [-16..16] at dx=36!
            e_scaled = m.add_prop("models/props_test/small_crate.mdl", (300, 0, 0), solid=6)
            e_scaled.properties["uniformscale"] = "2.0"
            m.add_prop("models/props_test/small_crate.mdl", (336, 0, 0), solid=6)

            # 3) Complete engulfment: small crate completely inside big crate (no triangle crossings!)
            m.add_prop("models/props_test/big_crate.mdl", (-300, 0, 0), solid=6)
            m.add_prop("models/props_test/small_crate.mdl", (-300, 0, 32), solid=6)

            res = audit_geometry(m.build(), cat, _asset_cache=AssetMeshCache())
            overlaps = [f for f in res["findings"] if f["code"] == "GEO_PROP_PROP_OVERLAP"]
            self.assertEqual(len(overlaps), 3, f"Expected 3 exact prop-prop overlaps, got: {overlaps}")
            for f in overlaps:
                self.assertEqual(f["parameters"]["geometry_mode"], "exact_mesh")
                self.assertIn("pos", f)
                self.assertEqual(len(f["pos"]), 3)

            # Verify diagonal crossing centroid is near (0, 0, 10)
            diag = next(f for f in overlaps if "solid_bar" in f["parameters"]["model_a"])
            self.assertAlmostEqual(diag["pos"][0], 0.0, delta=10.0)
            self.assertAlmostEqual(diag["pos"][1], 0.0, delta=10.0)
            self.assertEqual(diag["parameters"]["solid_a"], 0)
            self.assertEqual(diag["parameters"]["solid_b"], 0)

            # Verify engulfment flag
            engulfed = [f for f in overlaps if f["parameters"]["engulfed"]]
            self.assertEqual(len(engulfed), 1)

    def test_prop_vs_convex_brush_box_and_wedge_positive_and_negative(self) -> None:
        """Exact convex brush test catches box/wedge penetration (incl. solid=0) while rejecting AABB-only wedge overhang."""
        cube_v, cube_t = _box_mesh((-24.0, -24.0, 0.0), (24.0, 24.0, 48.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {"models/props_test/crate48.mdl": {"verts": cube_v, "tris": cube_t, "has_phy": True}},
            )
            m = _base_room()
            # Ramp rising from z=0 at x=0 to z=128 at x=128 (slope plane: z <= x)
            m.add_ramp((0, -64, 0), (128, 64, 128), ascend_toward="+x", label="test_ramp")
            # Negative control: crate sitting cleanly on an elevated platform above the lower half of the ramp!
            # Ramp AABB is [0..128]x[-64..64]x[0..128]. At x=24, ramp slope Z is only 24..48, so a crate at z=80..128
            # overlaps the ramp's AABB [0..128, 0..128], yet is 100% OUTSIDE the convex wedge half-space!
            m.add_box((-32, -64, 64), (48, 64, 80), material="CONCRETE/CONCRETEWALL001A", label="overhang_ledge")
            m.add_prop("models/props_test/crate48.mdl", (24, 0, 80), solid=6)

            # Positive 1: rotated solid=0 prop piercing a vertical wall brush
            m.add_box((-300, -128, 0), (-268, 128, 192), material="BRICK/BRICKWALL001A", label="pierced_wall")
            m.add_prop("models/props_test/crate48.mdl", (-268, 0, 0), angles=(0, 30, 0), solid=0)

            # Positive 2: prop partially piercing directly into the sloped interior of a second wedge ramp
            # Ramp slope is z = x - 300; crate at (360, 0, 48) spans x=[336..384], z=[48..96],
            # so the diagonal slope cuts cleanly through the lower half of the crate (~25 HU deep).
            m.add_ramp((300, -64, 0), (428, 64, 128), ascend_toward="+x", label="pierced_ramp")
            m.add_prop("models/props_test/crate48.mdl", (360, 0, 48), solid=6)

            # Positive 3: prop completely buried inside a solid concrete pillar
            m.add_box((500, -64, 0), (628, 64, 128), material="CONCRETE/CONCRETEWALL001A", label="burial_block")
            m.add_prop("models/props_test/crate48.mdl", (564, 0, 32), solid=6)

            res = audit_geometry(m.build(), cat, _asset_cache=AssetMeshCache())
            brush_hits = [f for f in res["findings"] if f["code"] == "GEO_PROP_BRUSH_OVERLAP"]
            buried_hits = [f for f in res["findings"] if f["code"] == "GEO_PROP_BURIED"]

            hit_brushes = {r for f in brush_hits for r in f["related"]}
            self.assertNotIn("test_ramp", hit_brushes, "Disjoint crate in wedge AABB must NOT trigger false overlap")
            self.assertIn("pierced_wall", hit_brushes)
            self.assertIn("pierced_ramp", hit_brushes)
            self.assertEqual(len(buried_hits), 1)
            self.assertIn("burial_block", buried_hits[0]["related"])
            # Buried prop must NOT be double-reported as GEO_PROP_BRUSH_OVERLAP for the same brush
            self.assertNotIn("burial_block", hit_brushes)

    def test_approx_mdl_bbox_and_no_catalog_distinguished_from_exact_mesh(self) -> None:
        """Missing mesh (.mdl bbox only) and missing catalog must report approximation mode & limitations."""
        with tempfile.TemporaryDirectory() as tmp:
            # Model with MDL bbox only (no .vvd / .vtx)
            cat = _make_catalog_with_models(
                Path(tmp),
                {
                    "models/props_test/bbox_only_crate.mdl": {
                        "mins": (-32.0, -32.0, 0.0),
                        "maxs": (32.0, 32.0, 64.0),
                        "include_mesh": False,
                        "has_phy": True,
                    }
                },
            )
            m = _base_room()
            m.add_prop("models/props_test/bbox_only_crate.mdl", (0, 0, 0), solid=6)
            m.add_prop("models/props_test/bbox_only_crate.mdl", (24, 0, 0), solid=6)
            vmf = m.build()

            # 1) With catalog containing MDL-only asset -> approx_obb
            res_bbox = audit_geometry(vmf, cat, _asset_cache=AssetMeshCache())
            self.assertEqual(res_bbox["stats"]["props_with_exact_mesh"], 0)
            self.assertEqual(res_bbox["stats"]["props_with_mdl_bbox_only"], 2)
            self.assertTrue(any("OBB approximations" in lim for lim in res_bbox["limitations"]))
            approx = [f for f in res_bbox["findings"] if f["code"] == "GEO_PROP_PROP_BBOX_APPROX"]
            self.assertEqual(len(approx), 1)
            self.assertEqual(approx[0]["parameters"]["geometry_mode"], "approx_obb")
            self.assertEqual(approx[0]["severity"], "warning")

            # 2) Without catalog -> fallback_box
            res_nocat = audit_geometry(vmf, catalog=None, _asset_cache=AssetMeshCache())
            self.assertEqual(res_nocat["stats"]["props_with_fallback_box"], 2)
            self.assertTrue(any("AssetCatalog not provided" in lim for lim in res_nocat["limitations"]))
            fb = [f for f in res_nocat["findings"] if f["code"] == "GEO_PROP_PROP_BBOX_APPROX"]
            self.assertEqual(len(fb), 1)
            self.assertEqual(fb[0]["parameters"]["geometry_mode"], "fallback_box")
            self.assertEqual(fb[0]["severity"], "info")

    def test_visible_brush_zfighting_positive_and_abutting_occluded_negatives(self) -> None:
        """Detect visible coplanar overlapping faces while ignoring abutting opposite faces and occluded interiors."""
        m = _base_room()
        # Negative 1: two cleanly abutting world walls sharing x=0 (opposite normals +X and -X)
        m.add_box((-64, -128, 0), (0, 128, 128), material="BRICK/BRICKWALL001A", label="abut_west")
        m.add_box((0, -128, 0), (64, 128, 128), material="CONCRETE/CONCRETEWALL001A", label="abut_east")

        # Negative 2: two coplanar +Y faces at y=400 that are completely buried inside an enclosing solid cover wall
        m.add_box((200, 368, 0), (264, 400, 96), material="BRICK/BRICKWALL001A", label="occ_a")
        m.vmf.add_entity(
            Entity(
                classname="func_detail",
                brushes=[Brush.box((216, 384, 16), (248, 400, 80), material="METAL/IBEAM001", label="occ_b")],
            )
        )
        m.add_box((192, 400, 0), (272, 432, 112), material="CONCRETE/CONCRETEWALL001A", label="occ_shield")

        # Positive: exposed func_detail trim coplanar on y=-300 with world brick wall (different material)
        m.add_box((-128, -332, 0), (128, -300, 128), material="BRICK/BRICKWALL001A", label="zfight_wall")
        m.vmf.add_entity(
            Entity(
                classname="func_detail",
                brushes=[Brush.box((-64, -316, 32), (64, -300, 96), material="METAL/IBEAM001", label="zfight_trim")],
            )
        )

        res = audit_geometry(m.build(), catalog=None)
        zf = [f for f in res["findings"] if f["code"] == "GEO_BRUSH_ZFIGHT"]
        self.assertEqual(len(zf), 1, f"Expected exactly 1 exposed z-fight, got: {zf}")
        self.assertAlmostEqual(zf[0]["parameters"]["overlap_area_hu2"], 128.0 * 64.0, delta=5.0)
        self.assertEqual(zf[0]["severity"], "error")
        involved = {zf[0]["subject"], *zf[0]["related"]}
        self.assertEqual(involved, {"zfight_wall", "zfight_trim"})

    def test_floating_and_buried_props_pickups_displacement_and_wall_mount(self) -> None:
        """Detect floating/buried props and pickups while respecting wall-mounts and displacement surfaces."""
        cube_v, cube_t = _box_mesh((-24.0, -24.0, 0.0), (24.0, 24.0, 48.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {
                    "models/props_test/crate48.mdl": {"verts": cube_v, "tris": cube_t, "has_phy": True},
                    "models/props_lights/wall_lamp.mdl": {"verts": cube_v, "tris": cube_t, "has_phy": False},
                },
            )
            m = _base_room()
            # 1) Floating crate 64 HU above floor in open air -> GEO_PROP_FLOATING (warning)
            m.add_prop("models/props_test/crate48.mdl", (0, 0, 64), solid=6)

            # 2) Clean wall-mounted prop touching wall at x=-400 -> NOT floating
            m.add_box((-432, -128, 0), (-400, 128, 256), material="BRICK/BRICKWALL001A", label="mount_wall")
            m.add_prop("models/props_test/crate48.mdl", (-376, 0, 128), solid=6)
            m.add_prop("models/props_lights/wall_lamp.mdl", (-376, 64, 160), solid=0)

            # 3) Raised displacement mound (+64 HU at center): one crate sitting ON top (clean), one buried UNDERNEATH
            m.add_displacement_patch(
                (200, -128, 0),
                (456, 128, 32),
                material="NATURE/GRASSFLOOR002A",
                height_fn=lambda x, y: 64.0,  # flat raised displacement surface at z = 32 + 64 = 96
                power=2,
                face="top",
                label="test_disp",
            )
            m.add_prop("models/props_test/crate48.mdl", (328, 0, 96), solid=6)  # cleanly supported on disp at z=96
            m.add_prop("models/props_test/crate48.mdl", (260, 0, 0), solid=6)  # top z=48 < disp z=96 -> buried!

            # 4) Pickups: clean on floor, floating 48 HU high, and buried inside solid block
            m.add_pickup("health_medium", (-200, -200, 0))  # clean (z=4)
            m.add_pickup("health_small", (0, -200, 48))  # floating (z=52, gap=52 > 24)
            m.add_box((160, -264, 0), (240, -184, 64), material="CONCRETE/CONCRETEWALL001A", label="pickup_tomb")
            m.add_pickup("ammo_medium", (200, -224, 16))  # buried inside pickup_tomb

            res = audit_geometry(m.build(), cat, _asset_cache=AssetMeshCache())
            by_code: dict[str, list[dict]] = {}
            for f in res["findings"]:
                by_code.setdefault(f["code"], []).append(f)

            self.assertEqual(len(by_code.get("GEO_PROP_FLOATING", [])), 1)
            self.assertEqual(by_code["GEO_PROP_FLOATING"][0]["severity"], "warning")
            self.assertAlmostEqual(by_code["GEO_PROP_FLOATING"][0]["parameters"]["gap_hu"], 64.0, delta=1.0)

            self.assertEqual(len(by_code.get("GEO_PROP_BURIED", [])), 1)
            self.assertAlmostEqual(by_code["GEO_PROP_BURIED"][0]["pos"][0], 260.0, delta=1.0)

            self.assertEqual(len(by_code.get("GEO_PICKUP_FLOATING", [])), 1)
            self.assertEqual(by_code["GEO_PICKUP_FLOATING"][0]["severity"], "warning")

            self.assertEqual(len(by_code.get("GEO_PICKUP_BURIED", [])), 1)
            self.assertEqual(by_code["GEO_PICKUP_BURIED"][0]["severity"], "error")

    def test_missing_cover_collision_evidence_and_clip_brush_compensation(self) -> None:
        """Flag cover props with solid=0 (unclipped) or solid=6 without .phy; skip clipped, .phy+solid=6, and parented props."""
        crate_v, crate_t = _box_mesh((-32.0, -32.0, 0.0), (32.0, 32.0, 64.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {
                    "models/props_2fort/miningcrate001.mdl": {"verts": crate_v, "tris": crate_t, "has_phy": True},
                    "models/props_test/ghost_box.mdl": {"verts": crate_v, "tris": crate_t, "has_phy": False},
                    "models/props_trainyard/bomb_cart.mdl": {"verts": crate_v, "tris": crate_t, "has_phy": True},
                },
            )
            m = _base_room()
            # 1) Cover crate with solid=0 and NO clip brush -> GEO_COVER_NO_COLLISION (warning)
            m.add_prop("models/props_2fort/miningcrate001.mdl", (-200, 0, 0), solid=0)

            # 2) Cover crate with solid=0 WITH compensating TOOLS/TOOLSPLAYERCLIP -> CLEAN!
            m.add_prop("models/props_2fort/miningcrate001.mdl", (0, 0, 0), solid=0)
            m.add_box((-32, -32, 0), (32, 32, 64), material="TOOLS/TOOLSPLAYERCLIP", label="crate_clip")

            # 3) Prop with solid=6 on a model that has NO `.phy` file -> GEO_COVER_MISSING_PHY (warning)
            m.add_prop("models/props_test/ghost_box.mdl", (200, 0, 0), solid=6)

            # 4) Prop with solid=6 and valid `.phy` -> CLEAN!
            m.add_prop("models/props_2fort/miningcrate001.mdl", (400, 0, 0), solid=6)

            # 5) Parented bomb_cart with solid=0 (inherits collision from func_tracktrain) -> CLEAN!
            cart = m.add_prop("models/props_trainyard/bomb_cart.mdl", (-400, 0, 0), solid=0)
            cart.properties["parentname"] = "pl_cart_train"

            res = audit_geometry(m.build(), cat, _asset_cache=AssetMeshCache())
            no_col = [f for f in res["findings"] if f["code"] == "GEO_COVER_NO_COLLISION"]
            no_phy = [f for f in res["findings"] if f["code"] == "GEO_COVER_MISSING_PHY"]
            self.assertEqual(len(no_col), 1)
            self.assertEqual(no_col[0]["severity"], "warning")
            self.assertAlmostEqual(no_col[0]["pos"][0], -200.0, delta=1.0)

            self.assertEqual(len(no_phy), 1)
            self.assertEqual(no_phy[0]["severity"], "warning")
            self.assertAlmostEqual(no_phy[0]["pos"][0], 200.0, delta=1.0)

    def test_intentional_contact_noise_filtering_skybox_skip_and_duplicate_grouping(self) -> None:
        """Rails, foliage clusters, rock outcrops, and 3D skybox props produce zero noise; 6 identical errors group cleanly."""
        rail_v, rail_t = _box_mesh((-16.0, -64.0, 0.0), (16.0, 64.0, 6.0))
        tree_v, tree_t = _box_mesh((-48.0, -48.0, 0.0), (48.0, 48.0, 192.0))
        rock_v, rock_t = _box_mesh((-40.0, -40.0, 0.0), (40.0, 40.0, 64.0))
        crate_v, crate_t = _box_mesh((-20.0, -20.0, 0.0), (20.0, 20.0, 40.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {
                    "models/props_mining/track_straight_128.mdl": {
                        "verts": rail_v,
                        "tris": rail_t,
                        "has_phy": False,
                    },
                    "models/props_foliage/tree_pine_small.mdl": {"verts": tree_v, "tris": tree_t, "has_phy": False},
                    "models/props_forest/rock006.mdl": {"verts": rock_v, "tris": rock_t, "has_phy": True},
                    "models/props_test/float_crate.mdl": {"verts": crate_v, "tris": crate_t, "has_phy": True},
                },
            )
            m = _base_room()
            # Overlapping rails (curve junction)
            m.add_prop("models/props_mining/track_straight_128.mdl", (0, 0, 0), angles=(0, 0, 0), solid=0)
            m.add_prop("models/props_mining/track_straight_128.mdl", (10, 110, 0), angles=(0, 20, 0), solid=0)
            # Overlapping foliage cluster
            m.add_prop("models/props_foliage/tree_pine_small.mdl", (-300, -300, 0), solid=0)
            m.add_prop("models/props_foliage/tree_pine_small.mdl", (-270, -290, 0), solid=0)
            # Overlapping rock outcrop + terrain cliff
            m.add_box((200, -400, 0), (360, -240, 128), material="NATURE/ROCKWALL003A", label="cliff_rock")
            m.add_prop("models/props_forest/rock006.mdl", (210, -320, 0), solid=6)
            m.add_prop("models/props_forest/rock006.mdl", (230, -300, 0), solid=6)
            # 3D Skybox chamber far below playable space
            m.add_skybox_shell((-256, -256, -4200), (256, 256, -3800), floor_material="TOOLS/TOOLSSKYBOX")
            m.vmf.add_entity(Entity(classname="sky_camera", properties={"origin": "0 0 -4096", "scale": "16"}))
            m.add_prop("models/props_test/float_crate.mdl", (0, 0, -4000), solid=0)  # skipped as 3D skybox!

            # 6 identical floating crates -> should group into 1 finding with grouped_count=6
            for k in range(6):
                m.add_prop("models/props_test/float_crate.mdl", (-500 + k * 140, 400, 80), solid=6)

            res = audit_geometry(m.build(), cat, _asset_cache=AssetMeshCache())
            self.assertEqual(res["stats"]["props_skybox_skipped"], 1)
            self.assertEqual(
                len(res["findings"]), 1, f"Expected only the 1 grouped floating finding, got: {res['findings']}"
            )
            f = res["findings"][0]
            self.assertEqual(f["code"], "GEO_PROP_FLOATING")
            self.assertEqual(f["parameters"]["grouped_count"], 6)
            self.assertEqual(len(f["parameters"]["examples"]), 6)
            self.assertIn("+5 more similar occurrences", f["message"])

    def test_deep_mode_prop_zfight_duplicate_caching_and_non_mutation(self) -> None:
        """Deep mode catches prop-brush coplanar z-fighting and coincident duplicates; caching & JSON work cleanly."""
        cube_v, cube_t = _box_mesh((-32.0, -32.0, 0.0), (32.0, 32.0, 64.0))

        with tempfile.TemporaryDirectory() as tmp:
            cat = _make_catalog_with_models(
                Path(tmp),
                {"models/props_test/crate64.mdl": {"verts": cube_v, "tris": cube_t, "has_phy": True}},
            )
            m = _base_room()
            # The first prop merely abuts the wall. The second shares its
            # outward face over 64x64 HU and competes for visible pixels.
            m.add_box((-232, -128, 0), (-200, 128, 192), material="BRICK/BRICKWALL001A", label="flush_wall")
            m.add_prop("models/props_test/crate64.mdl", (-168, 0, 0), solid=6)
            m.add_prop("models/props_test/crate64.mdl", (-232, 80, 16), solid=6)
            # Coincident duplicate prop at (200, 0, 0)
            m.add_prop("models/props_test/crate64.mdl", (200, 0, 0), solid=6)
            m.add_prop("models/props_test/crate64.mdl", (200.5, 0, 0), solid=6)

            vmf = m.build()
            before_ids = [b.solid_id for b in vmf.world_brushes]
            cache = AssetMeshCache()

            res1 = audit_geometry(vmf, cat, deep=True, _asset_cache=cache)
            res2 = audit_geometry(vmf, cat, deep=True, _asset_cache=cache)

            # Verify non-mutation & JSON serializability
            self.assertEqual([b.solid_id for b in vmf.world_brushes], before_ids)
            json.dumps(res1)

            codes = {f["code"] for f in res1["findings"]}
            self.assertIn("GEO_PROP_BRUSH_ZFIGHT", codes)
            fights = [f for f in res1["findings"] if f["code"] == "GEO_PROP_BRUSH_ZFIGHT"]
            self.assertEqual(len(fights), 1)
            self.assertAlmostEqual(fights[0]["pos"][1], 80)
            self.assertIn("GEO_PROP_DUPLICATE", codes)
            self.assertGreater(res2["stats"]["models_cached_hits"], res1["stats"]["models_cached_hits"])

            # Verify pure-Python fallback path (HAS_NUMPY=False) yields identical findings
            from unittest.mock import patch

            with patch("tf2_forge.audit.geometry.HAS_NUMPY", False):
                res_pure = audit_geometry(vmf, cat, deep=True, _asset_cache=cache)
            self.assertEqual(res_pure["stats"]["used_numpy"], False)
            self.assertEqual(
                [(f["code"], f["subject"], f.get("pos")) for f in res_pure["findings"]],
                [(f["code"], f["subject"], f.get("pos")) for f in res1["findings"]],
            )

    def test_large_map_pl_granary_aqueduct_warm_timing_with_installed_catalog(self) -> None:
        """Integration benchmark on `maps/pl_granary_aqueduct.py` with local TF2 AssetCatalog."""
        try:
            install = find_tf2_install()
        except FileNotFoundError as exc:
            self.skipTest(f"Local TF2 installation not available: {exc}")

        repo_root = Path(__file__).resolve().parent.parent
        map_path = repo_root / "maps" / "pl_granary_aqueduct.py"
        if not map_path.is_file():
            self.skipTest(f"Map script not found: {map_path}")

        catalog = AssetCatalog.from_install(install)
        vmf = load_map_script(map_path)
        cache = AssetMeshCache()

        # Cold run populates cache
        res_cold = audit_geometry(vmf, catalog, deep=False, _asset_cache=cache)
        # Warm run exercises cached assets + BVHs
        res_warm = audit_geometry(vmf, catalog, deep=False, _asset_cache=cache)

        self.assertGreater(res_warm["stats"]["props_with_exact_mesh"], 400)
        self.assertEqual(res_warm["stats"]["props_with_fallback_box"], 0)
        self.assertEqual(res_warm["stats"]["models_cached_hits"], res_warm["stats"]["props_total"])
        self.assertEqual(res_cold["stats"]["findings_total"], res_warm["stats"]["findings_total"])

        # Validate schema & JSON serializability of every finding
        json.dumps(res_warm)
        for f in res_warm["findings"]:
            self.assertIn("code", f)
            self.assertIn(f["severity"], ("error", "warning", "info"))
            self.assertIsInstance(f["message"], str)
            self.assertIsInstance(f["subject"], str)
            self.assertIsInstance(f["related"], list)
            self.assertIsInstance(f["parameters"], dict)
            if "pos" in f:
                self.assertEqual(len(f["pos"]), 3)


if __name__ == "__main__":
    unittest.main()
