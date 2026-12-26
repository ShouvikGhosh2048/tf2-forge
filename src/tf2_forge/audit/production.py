"""Read back the compiler's output. The measurements describe the build, not its design quality."""

from __future__ import annotations

import math
import re
import struct
from collections import Counter
from pathlib import Path

from tf2_forge.maps.vmf import VMFMap, _dot, _length, _sub, plane_outward_normal


def _nearby_labels(vmf, pos):
    """Suggest source brushes whose half-spaces contain a reported BSP point."""
    brushes = list(vmf.world_brushes) + [b for e in vmf.entities for b in e.brushes]
    labels = []
    for brush in brushes:
        for side in brush.sides:
            n = plane_outward_normal(side.p1, side.p2, side.p3)
            if _dot(n, _sub(pos, side.p1)) > _length(n) * 1.0:
                break
        else:
            labels.append(brush.label or f"brush#{brush.solid_id}")
    return labels[:8]


def small_faces(bsp, vmf, count):
    """Locate slivers only when VRAD flags one. It does not print face indices."""
    import numpy as np

    v, e, s = bsp.vertexes(), bsp.edges(), bsp.surfedges()
    faces = bsp.faces()
    if not len(faces):
        faces = bsp.faces(hdr=True)
    spots = []
    for i, face in enumerate(faces):
        if face["numedges"] < 3:
            continue
        points = bsp.face_verts(face, v, e, s).astype(float)
        fan = points[1:] - points[0]
        area = float(np.linalg.norm(np.cross(fan[:-1], fan[1:]).sum(axis=0)) / 2)
        if area < 1:
            spots.append((area, i, points.mean(axis=0).round(2).tolist()))
    return [
        {"face": i, "area_hu2": round(area, 5), "pos": pos, "nearby_brushes": _nearby_labels(vmf, pos) if vmf else []}
        for area, i, pos in sorted(spots)[: min(12, count)]
    ]


def visibility(data: bytes) -> dict:
    """Mean and 95th percentile cluster visibility. Each PVS row is byte-RLE."""
    if not data:
        return {}
    (count,) = struct.unpack_from("<i", data)
    if count == 0:
        return {}
    if not 0 < count <= 65536 or len(data) < 4 + 8 * count:
        raise ValueError("Invalid BSP visibility directory")
    rows = []
    cache = {}
    for i in range(count):
        (offset,) = struct.unpack_from("<i", data, 4 + 8 * i)
        if offset not in cache:
            p = offset
            if not 4 + count * 8 <= p < len(data):
                raise ValueError("Invalid PVS offset")
            seen = bits = 0
            while bits < count:
                b = data[p]
                p += 1
                if b:
                    seen += (b & ((1 << min(8, count - bits)) - 1)).bit_count()
                    bits += 8
                else:
                    if not data[p]:
                        raise ValueError("Invalid PVS run")
                    bits += data[p] * 8
                    p += 1
            cache[offset] = seen
        rows.append(cache[offset])
    rows.sort()
    return {
        "clusters": count,
        "mean_pct": round(100 * sum(rows) / count**2, 2),
        "p95_pct": round(100 * rows[math.ceil(0.95 * count) - 1] / count, 2),
    }


def production(path: Path, vmf: VMFMap | None, logs: list[Path]) -> dict:
    from tf2_forge.studio.bsp import BSP

    bsp = BSP(path)
    issues = []
    limits = []
    objects = bsp.static_props()[1]
    stats = {
        "static_props": len(objects),
        "displacements": len(bsp.dispinfo()),
        "cubemap_samples": len(bsp.lump("CUBEMAPS")) // 16,
        "world_faces": int(bsp.models()[0]["numfaces"]),
    }
    try:
        stats["pvs"] = visibility(bsp.lump("VISIBILITY"))
    except (IndexError, ValueError, struct.error) as exc:
        stats["pvs"] = {}
        limits.append(f"Could not decode PVS ({exc})")
    if not stats["pvs"]:
        limits.append("Visibility was not baked or could not be measured.")
    stats["lighting"] = [name for name, lump in (("LDR", "LIGHTING"), ("HDR", "LIGHTING_HDR")) if bsp.lump(lump)]
    if not stats["lighting"]:
        limits.append("No baked lighting. Use --profile fast for a lit review.")
    if vmf is not None:

        def canonical(s):
            return s.lower().replace("\\", "/")

        authored = Counter(
            canonical(e.properties.get("model", "")) for e in vmf.entities if e.classname == "prop_static"
        )
        actual = Counter(canonical(p["model"]) for p in objects)
        for model in authored - actual:
            issues.append(
                {
                    "code": "DROPPED_STATIC_PROP",
                    "severity": "error",
                    "subject": model,
                    "message": f"VBSP retained {actual[model]}/{authored[model]} instances of {model}. "
                    "Check static compatibility and location in vbsp.log.",
                }
            )
        overlay_count = len(bsp.lump("OVERLAYS")) // 352
        stats["overlays"] = overlay_count
        expected = sum(e.classname == "info_overlay" for e in vmf.entities)
        if overlay_count < expected:
            issues.append(
                {
                    "code": "OVERLAY_LOSS",
                    "severity": "warning",
                    "message": f"Only {overlay_count}/{expected} overlay records. Inspect bound faces.",
                }
            )
    seen = set()
    for log in logs:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if (log, line.strip()) in seen:
                continue
            if re.search(
                r"outside the map|areaportal.*(doesn.t|does not|nothing)|[1-9]\d* degenerate faces|"
                r"prop_static.*(deleted|error)|warning:.*(material|texture).*not found",
                line,
                re.IGNORECASE,
            ):
                seen.add((log, line.strip()))
                issue = {
                    "code": "COMPILER_WARNING",
                    "severity": "warning",
                    "subject": log.name,
                    "message": line.strip()[:400],
                }
                match = re.search(r"(\d+) degenerate faces", line, re.IGNORECASE)
                if match:
                    spots = small_faces(bsp, vmf, int(match[1]))
                    if spots:
                        issue.update(
                            pos=spots[0]["pos"],
                            candidates=spots,
                            next_action="Inspect these small faces and nearby brush labels. VRAD does not identify the exact face.",
                        )
                issues.append(issue)
    return {"stats": stats, "findings": issues, "limitations": limits}
