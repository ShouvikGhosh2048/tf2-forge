"""Structural and asset validation for VMF maps."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tf2_forge.assets import AssetCatalog
from tf2_forge.maps.vmf import Brush, Side, VMFMap, _cross, _dot, _length, plane_outward_normal

SKYBOX_SUFFIXES = ("up", "dn", "lf", "rt", "ft", "bk")
_UV_RE = re.compile(
    r"^\[\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*\]\s*(-?\d+(?:\.\d+)?)$"
)


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """A single structured validation or compilation diagnostic."""

    code: str
    severity: str  # "error" | "warning"
    message: str
    stage: str = "validate"
    subject_id: int | None = None
    next_action: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "stage": self.stage,
            "message": self.message,
        }
        if self.subject_id is not None:
            out["subject_id"] = self.subject_id
        if self.next_action:
            out["next_action"] = self.next_action
        return out


def validate_payload_round_spawns(entities) -> list[Diagnostic]:
    """Check the initial team bindings used by a named CP round, in VMF or BSP.

    A watcher and a master alone work with enabled team spawns. Adding a
    team_control_point_round changes how TF2 selects the starting groups.
    Later rooms can still be brought up via normal capture I/O.
    """
    rounds = []
    spawns = []
    payload = False
    for classname, properties in entities:
        if classname == "team_train_watcher":
            payload = True
        elif classname == "team_control_point_round":
            rounds.append(properties.get("targetname", "").strip())
        elif classname == "info_player_teamspawn":
            props = {k.lower(): str(v).strip().lower() for k, v in properties.items()}
            if props.get("matchsummary", "0") in ("0", ""):
                spawns.append(props)
    if not payload or not rounds:
        return []
    issues = []
    for name in rounds:
        for label, key in (("RED", "round_redspawn"), ("BLU", "round_bluespawn")):
            if name and any(s.get(key, "") == name.lower() for s in spawns):
                continue
            # Associated CPs and complex multi-stage round logic can provide
            # a different activation path. Require a live check in those cases.
            alternative = len(rounds) != 1 or any(s.get("controlpoint") for s in spawns)
            issues.append(Diagnostic(
                code="payload.round_spawn_binding",
                severity="warning" if alternative else "error",
                message=f"{label} has no starting spawn bound to team_control_point_round "
                        f"'{name or '(unnamed)'}' via {key}. TF2 may fall back to the same slot for both teams.",
                next_action=f"Set {key} on {label}'s initial slots to the round targetname. "
                            "For single-stage Payload with capture-driven spawns, omit the round entity. "
                            "Confirm actual team positions with maps smoke.",
            ))
    return issues


def validate_vmf_structure(vmf: VMFMap) -> list[Diagnostic]:
    """Run cheap, always-on structural validation on a `VMFMap`.

    Checks:
    - World has at least one brush (and flags missing world brushes)
    - Finite coordinates, non-degenerate planes, valid UV axes & positive texture scale
    - Consistent brush half-spaces (every side plane has >= 4 faces per solid and non-zero normal)
    - Unique assigned IDs
    - Entity integrity (at least one `info_player_teamspawn`, KOTH/resupply targetname links)
    """
    vmf.assign_ids()
    diagnostics = validate_payload_round_spawns((e.classname, e.properties) for e in vmf.entities)

    if not vmf.world_brushes:
        diagnostics.append(
            Diagnostic(
                code="VMF_NO_WORLD_BRUSHES",
                severity="error",
                message="Map has zero world brushes; Source maps must be sealed by world brushes.",
                next_action="Add world geometry (e.g., builder.add_skybox_shell(...)).",
            )
        )

    seen_ids: set[int] = {1}

    def _check_id(obj_id: int, label: str) -> None:
        if obj_id in seen_ids:
            diagnostics.append(
                Diagnostic(
                    code="VMF_DUPLICATE_ID",
                    severity="error",
                    message=f"Duplicate VMF id {obj_id} on {label}.",
                    subject_id=obj_id,
                )
            )
        seen_ids.add(obj_id)

    def _check_brush(brush: Brush, owner: str) -> None:
        _check_id(brush.solid_id, f"{owner} solid")
        if len(brush.sides) < 4:
            diagnostics.append(
                Diagnostic(
                    code="VMF_DEGENERATE_BRUSH",
                    severity="error",
                    message=f"Brush {brush.solid_id} ({owner}) has only {len(brush.sides)} sides (minimum 4).",
                    subject_id=brush.solid_id,
                    next_action="Ensure every brush is a closed convex polyhedron with at least 4 sides.",
                )
            )
            return

        # Compute approximate reference point from average of plane points
        pts = [pt for s in brush.sides for pt in (s.p1, s.p2, s.p3)]
        for pt in pts:
            if not all(math.isfinite(c) for c in pt):
                diagnostics.append(
                    Diagnostic(
                        code="VMF_NONFINITE_COORD",
                        severity="error",
                        message=f"Brush {brush.solid_id} contains non-finite coordinate {pt}.",
                        subject_id=brush.solid_id,
                        next_action="Replace NaN/Inf coordinates with finite Hammer units.",
                    )
                )
                return

        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        cz = sum(p[2] for p in pts) / len(pts)
        center = (cx, cy, cz)

        for side in brush.sides:
            _check_id(side.side_id, f"side of brush {brush.solid_id}")
            _check_side(side, brush.solid_id, center, diagnostics)

    world_min = [math.inf, math.inf, math.inf]
    world_max = [-math.inf, -math.inf, -math.inf]
    solid_world_planes: list[tuple[str, int, list[tuple[tuple[float, float, float], tuple[float, float, float]]]]] = []
    for brush in vmf.world_brushes:
        _check_brush(brush, brush.label or "world")
        planes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        all_sky = True
        for side in brush.sides:
            if not side.material.upper().startswith("TOOLS/TOOLSSKYBOX"):
                all_sky = False
            n = plane_outward_normal(side.p1, side.p2, side.p3)
            nlen = _length(n)
            if math.isfinite(nlen) and nlen >= 1e-6:
                planes.append((side.p1, (n[0] / nlen, n[1] / nlen, n[2] / nlen)))
            for pt in (side.p1, side.p2, side.p3):
                if all(math.isfinite(c) for c in pt):
                    for axis in range(3):
                        if pt[axis] < world_min[axis]:
                            world_min[axis] = pt[axis]
                        if pt[axis] > world_max[axis]:
                            world_max[axis] = pt[axis]
        if not all_sky and len(planes) >= 4:
            solid_world_planes.append((brush.label or f"brush_{brush.solid_id}", brush.solid_id, planes))
    has_world_bounds = all(math.isfinite(v) for v in world_min + world_max)

    def _point_inside_brush(pt: tuple[float, float, float], planes: list[tuple[tuple[float, float, float], tuple[float, float, float]]]) -> bool:
        for p1, n in planes:
            rel = (pt[0] - p1[0], pt[1] - p1[1], pt[2] - p1[2])
            if _dot(n, rel) >= -1e-2:
                return False
        return True

    targetnames: set[str] = set()
    spawn_teams: set[str] = set()
    has_light = False

    for ent in vmf.entities:
        _check_id(ent.entity_id, f"entity {ent.classname}")
        tname = ent.properties.get("targetname")
        if tname:
            targetnames.add(tname)
        if ent.classname == "info_player_teamspawn":
            spawn_teams.add(ent.properties.get("TeamNum", "0"))
        if ent.classname in ("light", "light_environment", "light_spot"):
            has_light = True

        origin_str = ent.properties.get("origin")
        if origin_str is not None:
            parts = origin_str.split()
            try:
                coords = [float(p) for p in parts]
            except ValueError:
                coords = []
            if len(coords) != 3 or not all(math.isfinite(c) for c in coords):
                diagnostics.append(
                    Diagnostic(
                        code="VMF_INVALID_ORIGIN",
                        severity="error",
                        message=f"Entity {ent.classname} (id={ent.entity_id}) has invalid origin {origin_str!r}.",
                        subject_id=ent.entity_id,
                    )
                )
            elif has_world_bounds and any(
                coords[a] < world_min[a] or coords[a] > world_max[a] for a in range(3)
            ):
                diagnostics.append(
                    Diagnostic(
                        code="VMF_ENTITY_OUTSIDE_WORLD",
                        severity="warning",
                        message=(
                            f"Entity {ent.classname} (id={ent.entity_id}) at {tuple(coords)} lies outside "
                            f"world brush bounds {tuple(world_min)}..{tuple(world_max)} and will likely leak."
                        ),
                        subject_id=ent.entity_id,
                        next_action="Move the entity inside the sealed skybox shell or expand add_skybox_shell bounds.",
                    )
                )
            elif ent.classname == "info_player_teamspawn":
                sx, sy, sz = coords
                hull_probes = (
                    (sx, sy, sz + 36.0),
                    (sx - 20.0, sy - 20.0, sz + 24.0),
                    (sx + 20.0, sy - 20.0, sz + 24.0),
                    (sx - 20.0, sy + 20.0, sz + 24.0),
                    (sx + 20.0, sy + 20.0, sz + 24.0),
                )
                for b_label, b_id, b_planes in solid_world_planes:
                    if any(_point_inside_brush(hp, b_planes) for hp in hull_probes):
                        diagnostics.append(
                            Diagnostic(
                                code="VMF_SPAWN_INSIDE_BRUSH",
                                severity="error",
                                message=(
                                    f"Player spawn (id={ent.entity_id}) at ({sx:.1f}, {sy:.1f}, {sz:.1f}) "
                                    f"intersects solid world brush {b_label!r} (id={b_id}) — player will spawn stuck."
                                ),
                                subject_id=ent.entity_id,
                                next_action="Move the spawn room/points or trim the overlapping wall/cliff brush.",
                            )
                        )
                        break

        for brush in ent.brushes:
            _check_brush(brush, f"entity {ent.classname}")

    if not spawn_teams:
        diagnostics.append(
            Diagnostic(
                code="TF2_NO_SPAWNS",
                severity="warning",
                message="Map has no info_player_teamspawn entities; players will not be able to join a team.",
                next_action="Add spawns via builder.add_spawn_room(...) or builder.add_team_spawn(...).",
            )
        )

    if not has_light:
        diagnostics.append(
            Diagnostic(
                code="TF2_NO_LIGHTS",
                severity="warning",
                message="Map has no light or light_environment entities; VRAD will render it dark/fullbright.",
                next_action="Add builder.add_sun() or builder.add_light(...).",
            )
        )

    # Check key TF2 targetname references (resupply, visualizer, capture area)
    for ent in vmf.entities:
        if ent.classname == "func_regenerate":
            assoc = ent.properties.get("associatedmodel", "")
            if assoc and assoc not in targetnames:
                diagnostics.append(
                    Diagnostic(
                        code="TF2_BROKEN_RESUPPLY_LINK",
                        severity="error",
                        message=f"func_regenerate (id={ent.entity_id}) references missing associatedmodel {assoc!r}.",
                        subject_id=ent.entity_id,
                        next_action="Ensure a prop_dynamic resupply locker exists with that exact targetname.",
                    )
                )
        elif ent.classname == "func_respawnroomvisualizer":
            room = ent.properties.get("respawnroomname", "")
            if room and room not in targetnames:
                diagnostics.append(
                    Diagnostic(
                        code="TF2_BROKEN_VISUALIZER_LINK",
                        severity="error",
                        message=f"func_respawnroomvisualizer (id={ent.entity_id}) references missing respawnroomname {room!r}.",
                        subject_id=ent.entity_id,
                        next_action="Set respawnroomname to an existing func_respawnroom targetname.",
                    )
                )
        elif ent.classname == "trigger_capture_area":
            cp = ent.properties.get("area_cap_point", "")
            if cp and cp not in targetnames:
                diagnostics.append(
                    Diagnostic(
                        code="TF2_BROKEN_CAP_LINK",
                        severity="error",
                        message=f"trigger_capture_area (id={ent.entity_id}) references missing area_cap_point {cp!r}.",
                        subject_id=ent.entity_id,
                        next_action="Set area_cap_point to an existing team_control_point targetname.",
                    )
                )
        elif ent.classname == "team_train_watcher":
            for key in ("train", "start_node", "goal_node"):
                ref = ent.properties.get(key, "")
                if not ref or ref not in targetnames:
                    diagnostics.append(
                        Diagnostic(
                            code="TF2_BROKEN_PAYLOAD_LINK",
                            severity="error",
                            message=f"team_train_watcher (id={ent.entity_id}) has missing/invalid {key}={ref!r}.",
                            subject_id=ent.entity_id,
                            next_action=f"Ensure {key} points to an existing entity targetname.",
                        )
                    )
            for idx in range(1, 9):
                for prefix in ("linked_cp_", "linked_pathtrack_"):
                    ref = ent.properties.get(f"{prefix}{idx}", "")
                    if ref and ref not in targetnames:
                        diagnostics.append(
                            Diagnostic(
                                code="TF2_BROKEN_PAYLOAD_LINK",
                                severity="error",
                                message=f"team_train_watcher (id={ent.entity_id}) references missing {prefix}{idx}={ref!r}.",
                                subject_id=ent.entity_id,
                            )
                        )
        elif ent.classname == "path_track":
            nxt = ent.properties.get("target", "")
            if nxt and nxt not in targetnames:
                diagnostics.append(
                    Diagnostic(
                        code="TF2_BROKEN_PATH_LINK",
                        severity="error",
                        message=f"path_track (id={ent.entity_id}) references missing next target {nxt!r}.",
                        subject_id=ent.entity_id,
                    )
                )
        elif ent.classname == "mapobj_cart_dispenser":
            trig = ent.properties.get("touch_trigger", "")
            if trig and trig not in targetnames:
                diagnostics.append(
                    Diagnostic(
                        code="TF2_BROKEN_DISPENSER_LINK",
                        severity="error",
                        message=f"mapobj_cart_dispenser (id={ent.entity_id}) references missing touch_trigger {trig!r}.",
                        subject_id=ent.entity_id,
                    )
                )

    return diagnostics


def _check_side(side: Side, solid_id: int, interior_ref: tuple[float, float, float], out: list[Diagnostic]) -> None:
    normal = plane_outward_normal(side.p1, side.p2, side.p3)
    nlen = _length(normal)
    if nlen < 1e-6:
        out.append(
            Diagnostic(
                code="VMF_DEGENERATE_PLANE",
                severity="error",
                message=f"Side {side.side_id} of brush {solid_id} has collinear/zero-area plane points.",
                subject_id=side.side_id,
                next_action="Ensure brush bounds have positive non-zero extents along all axes.",
            )
        )
        return

    # Check outward orientation relative to brush interior centroid
    rel = (side.p1[0] - interior_ref[0], side.p1[1] - interior_ref[1], side.p1[2] - interior_ref[2])
    if _dot(normal, rel) <= 0:
        out.append(
            Diagnostic(
                code="VMF_INVERTED_FACE",
                severity="error",
                message=f"Side {side.side_id} of brush {solid_id} points inward instead of outward.",
                subject_id=side.side_id,
                next_action="Reverse plane winding (swap p2 and p3) or use Brush.box()/Brush.wedge().",
            )
        )

    # Check UV axes format, positive scale, and non-parallel to plane normal
    mu = _UV_RE.match(side.uaxis.strip())
    mv = _UV_RE.match(side.vaxis.strip())
    if not mu or not mv:
        out.append(
            Diagnostic(
                code="VMF_INVALID_UV",
                severity="error",
                message=f"Side {side.side_id} of brush {solid_id} has malformed uaxis/vaxis.",
                subject_id=side.side_id,
            )
        )
        return

    u_vec = (float(mu.group(1)), float(mu.group(2)), float(mu.group(3)))
    u_scale = float(mu.group(5))
    v_vec = (float(mv.group(1)), float(mv.group(2)), float(mv.group(3)))
    v_scale = float(mv.group(5))

    if u_scale <= 0 or v_scale <= 0:
        out.append(
            Diagnostic(
                code="VMF_INVALID_TEXTURE_SCALE",
                severity="error",
                message=f"Side {side.side_id} of brush {solid_id} has non-positive texture scale ({u_scale}, {v_scale}).",
                subject_id=side.side_id,
            )
        )
    uv_cross = _cross(u_vec, v_vec)
    if abs(_dot(normal, uv_cross)) / nlen < 1e-4:
        out.append(
            Diagnostic(
                code="VMF_PERPENDICULAR_UV",
                severity="error",
                message=f"Side {side.side_id} of brush {solid_id} has UV axes perpendicular to face plane.",
                subject_id=side.side_id,
            )
        )


def validate_vmf_assets(vmf: VMFMap, catalog: AssetCatalog) -> list[Diagnostic]:
    """Check whether referenced materials, 6-face skybox materials, and models exist in `catalog`.

    Note: Catalog existence confirms an asset is present in mounted TF2/HL2/custom VPKs or loose
    custom directories, not full runtime suitability (e.g., whether a model supports `prop_static`
    vs `prop_dynamic`).
    """
    diagnostics: list[Diagnostic] = []

    # 1. Skybox 6 faces
    sky = vmf.skyname.strip()
    if sky:
        missing_faces: list[str] = []
        for suffix in SKYBOX_SUFFIXES:
            face_path = f"materials/skybox/{sky}{suffix}.vmt"
            if catalog.get(face_path) is None:
                missing_faces.append(face_path)
        if missing_faces:
            diagnostics.append(
                Diagnostic(
                    code="ASSET_MISSING_SKYBOX",
                    severity="error",
                    message=f"Skybox {sky!r} is missing {len(missing_faces)}/6 face material(s): {', '.join(missing_faces)}",
                    next_action="Search valid skyboxes with: tf2-forge assets search 'materials/skybox/*up.vmt' --kind material",
                )
            )

    # 2. Brush materials
    materials: set[str] = set()
    for brush in vmf.world_brushes:
        for side in brush.sides:
            materials.add(side.material)
    for ent in vmf.entities:
        for brush in ent.brushes:
            for side in brush.sides:
                materials.add(side.material)

    for mat in sorted(materials):
        if catalog.get(mat) is None:
            diagnostics.append(
                Diagnostic(
                    code="ASSET_NOT_IN_CATALOG",
                    severity="error",
                    message=f"Material {mat!r} was not found in mounted TF2/HL2/custom asset catalog.",
                    next_action=f"Search real materials with: tf2-forge assets search '{mat.split('/')[-1]}' --kind material",
                )
            )

    # 3. Entity models
    models: set[tuple[str, str, int]] = set()
    for ent in vmf.entities:
        model = ent.properties.get("model")
        if model and not model.startswith("*"):
            models.add((model, ent.classname, ent.entity_id))

    for model, classname, ent_id in sorted(models):
        if catalog.get(model) is None:
            diagnostics.append(
                Diagnostic(
                    code="ASSET_NOT_IN_CATALOG",
                    severity="error",
                    message=f"Model {model!r} on {classname} (id={ent_id}) was not found in mounted asset catalog.",
                    subject_id=ent_id,
                    next_action="Search real models with: tf2-forge assets search <keyword> --kind model",
                )
            )

    return diagnostics


def validate_vmf_file_assets(vmf_path: str | Path, catalog: AssetCatalog) -> list[Diagnostic]:
    """Validate skyname, brush materials, and entity models parsed from a raw `.vmf` file."""
    text = Path(vmf_path).read_text(encoding="utf-8", errors="replace")
    diagnostics: list[Diagnostic] = []

    if not re.search(r"^\s*world\s*\{", text, re.MULTILINE):
        diagnostics.append(
            Diagnostic(
                code="VMF_MALFORMED",
                severity="error",
                message=f"{Path(vmf_path).name} does not contain a valid `world {{ ... }}` block.",
                next_action="Provide a valid VMF file or author a Python map script (`def build() -> VMFMap`).",
            )
        )
        return diagnostics

    sky_m = re.search(r'"skyname"\s+"([^"]+)"', text)
    if sky_m:
        sky = sky_m.group(1).strip()
        missing = [
            f"materials/skybox/{sky}{s}.vmt"
            for s in SKYBOX_SUFFIXES
            if catalog.get(f"materials/skybox/{sky}{s}.vmt") is None
        ]
        if missing:
            diagnostics.append(
                Diagnostic(
                    code="ASSET_MISSING_SKYBOX",
                    severity="error",
                    message=f"Skybox {sky!r} missing {len(missing)}/6 face(s): {', '.join(missing)}",
                    next_action="Search valid skyboxes with: tf2-forge assets search 'materials/skybox/*up.vmt' --kind material",
                )
            )

    for mat in sorted(set(re.findall(r'"material"\s+"([^"]+)"', text))):
        if catalog.get(mat) is None:
            diagnostics.append(
                Diagnostic(
                    code="ASSET_NOT_IN_CATALOG",
                    severity="error",
                    message=f"Material {mat!r} was not found in mounted TF2/HL2/custom asset catalog.",
                    next_action=f"Search real materials with: tf2-forge assets search '{mat.split('/')[-1]}' --kind material",
                )
            )

    for model in sorted(set(re.findall(r'"model"\s+"([^"]+)"', text))):
        if model.startswith("*"):
            continue
        if catalog.get(model) is None:
            diagnostics.append(
                Diagnostic(
                    code="ASSET_NOT_IN_CATALOG",
                    severity="error",
                    message=f"Model {model!r} was not found in mounted asset catalog.",
                    next_action="Search real models with: tf2-forge assets search <keyword> --kind model",
                )
            )

    return diagnostics
