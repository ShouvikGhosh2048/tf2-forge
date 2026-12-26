"""Low-level Valve Map Format (`.vmf`) primitives, geometry helpers, and serializer.

Coordinates are in Hammer Units (HU), right-handed Z-up:
- +X = East, +Y = North, +Z = Up
- Box bounds are specified explicitly as `(mins, maxs)` where `mins < maxs`.
- VMF planes follow Hammer's outward-clockwise convention:
  `(p3 - p1) x (p2 - p1)` points OUTWARD from the brush interior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

Vec3 = tuple[float, float, float]
RampDirection = Literal["+x", "-x", "+y", "-y"]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _length(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _fmt_num(val: float) -> str:
    if abs(val) < 1e-9:
        return "0"
    if float(val).is_integer():
        return str(int(round(val)))
    formatted = f"{val:.4f}".rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _fmt_vec3(v: Vec3) -> str:
    return f"{_fmt_num(v[0])} {_fmt_num(v[1])} {_fmt_num(v[2])}"


def _escape_kv(val: str) -> str:
    return val.replace('"', "'").replace("\r", " ").replace("\n", " ")


def plane_outward_normal(p1: Vec3, p2: Vec3, p3: Vec3) -> Vec3:
    """Return the outward normal for a Hammer VMF plane `(p1) (p2) (p3)`."""
    return _cross(_sub(p3, p1), _sub(p2, p1))


def orient_plane_outward(p1: Vec3, p2: Vec3, p3: Vec3, interior_point: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    """Ensure `(p1, p2, p3)` follows Hammer outward winding relative to `interior_point`."""
    normal = plane_outward_normal(p1, p2, p3)
    if _dot(normal, _sub(p1, interior_point)) < 0:
        return (p1, p3, p2)
    return (p1, p2, p3)


def default_uv_axes(normal: Vec3, scale: float = 0.25, *, viewer_right_u: bool = False) -> tuple[str, str]:
    """Compute Hammer world-aligned `uaxis` and `vaxis` strings guaranteed non-degenerate.

    When `viewer_right_u=True` (used automatically on `SIGNS/` and `OVERLAYS/` brush faces),
    the horizontal U axis points to the viewer's right on all 4 cardinal walls so text/numbers
    never appear mirrored on west (`-X`) or north (`+Y`) faces.
    """
    ax, ay, az = abs(normal[0]), abs(normal[1]), abs(normal[2])
    s = _fmt_num(scale)
    if az >= ax and az >= ay:
        return (f"[1 0 0 0] {s}", f"[0 -1 0 0] {s}")
    if ax >= ay:
        if viewer_right_u and normal[0] < 0:
            return (f"[0 -1 0 0] {s}", f"[0 0 -1 0] {s}")
        return (f"[0 1 0 0] {s}", f"[0 0 -1 0] {s}")
    if viewer_right_u and normal[1] > 0:
        return (f"[-1 0 0 0] {s}", f"[0 0 -1 0] {s}")
    return (f"[1 0 0 0] {s}", f"[0 0 -1 0] {s}")


@dataclass(slots=True)
class DispInfo:
    """Source Engine VMF displacement surface definition attached to a quad `Side`."""

    power: int  # 2 (5x5), 3 (9x9), or 4 (17x17)
    startposition: Vec3
    normals: list[list[Vec3]]
    distances: list[list[float]]
    alphas: list[list[float]] | None = None
    elevation: float = 0.0
    subdiv: int = 0
    flags: int = 0


@dataclass(slots=True)
class Side:
    """A single planar face of a convex VMF brush."""

    p1: Vec3
    p2: Vec3
    p3: Vec3
    material: str
    uaxis: str = ""
    vaxis: str = ""
    rotation: float = 0.0
    lightmapscale: int = 16
    smoothing_groups: int = 0
    side_id: int = 0
    dispinfo: DispInfo | None = None

    def __post_init__(self) -> None:
        if not self.uaxis or not self.vaxis:
            normal = plane_outward_normal(self.p1, self.p2, self.p3)
            u, v = default_uv_axes(normal)
            if not self.uaxis:
                self.uaxis = u
            if not self.vaxis:
                self.vaxis = v

    @property
    def normal(self) -> Vec3:
        return plane_outward_normal(self.p1, self.p2, self.p3)


@dataclass(slots=True)
class Brush:
    """A convex solid composed of planar `Side` half-spaces."""

    sides: list[Side]
    solid_id: int = 0
    label: str = ""

    @classmethod
    def box(
        cls,
        mins: Vec3,
        maxs: Vec3,
        material: str = "DEV/DEV_MEASUREGENERIC01B",
        *,
        face_materials: dict[str, str] | None = None,
        texture_scale: float = 0.25,
        lightmapscale: int = 16,
        label: str = "",
    ) -> Brush:
        """Create an axis-aligned rectangular brush from `mins=(x0,y0,z0)` to `maxs=(x1,y1,z1)`.

        Optional `face_materials` keys: `"top"`, `"bottom"`, `"north"` (+Y), `"south"` (-Y),
        `"east"` (+X), `"west"` (-X).
        """
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        mats = face_materials or {}
        center: Vec3 = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5)

        raw_faces: list[tuple[str, Vec3, Vec3, Vec3]] = [
            ("top", (x0, y1, z1), (x1, y1, z1), (x1, y0, z1)),
            ("bottom", (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)),
            ("west", (x0, y1, z1), (x0, y0, z1), (x0, y0, z0)),
            ("east", (x1, y1, z0), (x1, y0, z0), (x1, y0, z1)),
            ("north", (x1, y1, z1), (x0, y1, z1), (x0, y1, z0)),
            ("south", (x1, y0, z0), (x0, y0, z0), (x0, y0, z1)),
        ]
        sides: list[Side] = []
        for face_name, p1, p2, p3 in raw_faces:
            op1, op2, op3 = orient_plane_outward(p1, p2, p3, center)
            face_mat = mats.get(face_name, material)
            is_text_mat = face_mat.upper().startswith(("SIGNS/", "OVERLAYS/"))
            u, v = default_uv_axes(
                plane_outward_normal(op1, op2, op3),
                scale=texture_scale,
                viewer_right_u=is_text_mat,
            )
            sides.append(
                Side(
                    p1=op1,
                    p2=op2,
                    p3=op3,
                    material=face_mat,
                    uaxis=u,
                    vaxis=v,
                    lightmapscale=lightmapscale,
                )
            )
        return cls(sides=sides, label=label)

    @classmethod
    def wedge(
        cls,
        mins: Vec3,
        maxs: Vec3,
        ascend_toward: RampDirection = "+x",
        material: str = "DEV/DEV_MEASUREGENERIC01B",
        *,
        slope_material: str | None = None,
        texture_scale: float = 0.25,
        lightmapscale: int = 16,
        label: str = "",
    ) -> Brush:
        """Create a 5-sided triangular prism ramp rising from `z0` to `z1` toward `ascend_toward`.

        `ascend_toward` in `{"+x", "-x", "+y", "-y"}` indicates the high vertical back face.
        """
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        xm, ym = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        # True centroid of a right triangular prism lies at 1/3 height from the base & back face
        if ascend_toward == "+x":
            interior: Vec3 = (x0 + (x1 - x0) * 0.75, ym, z0 + (z1 - z0) * 0.25)
            raw_faces = [
                ("bottom", (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)),
                ("back", (x1, y1, z0), (x1, y0, z0), (x1, y0, z1)),
                ("slope", (x0, y1, z0), (x1, y1, z1), (x1, y0, z1)),
                ("south", (x0, y0, z0), (x1, y0, z1), (x1, y0, z0)),
                ("north", (x1, y1, z0), (x1, y1, z1), (x0, y1, z0)),
            ]
        elif ascend_toward == "-x":
            interior = (x1 - (x1 - x0) * 0.75, ym, z0 + (z1 - z0) * 0.25)
            raw_faces = [
                ("bottom", (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)),
                ("back", (x0, y1, z1), (x0, y0, z1), (x0, y0, z0)),
                ("slope", (x0, y1, z1), (x1, y1, z0), (x1, y0, z0)),
                ("south", (x0, y0, z0), (x0, y0, z1), (x1, y0, z0)),
                ("north", (x1, y1, z0), (x0, y1, z1), (x0, y1, z0)),
            ]
        elif ascend_toward == "+y":
            interior = (xm, y0 + (y1 - y0) * 0.75, z0 + (z1 - z0) * 0.25)
            raw_faces = [
                ("bottom", (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)),
                ("back", (x1, y1, z1), (x0, y1, z1), (x0, y1, z0)),
                ("slope", (x0, y1, z1), (x1, y1, z1), (x1, y0, z0)),
                ("west", (x0, y0, z0), (x0, y1, z0), (x0, y1, z1)),
                ("east", (x1, y1, z1), (x1, y1, z0), (x1, y0, z0)),
            ]
        elif ascend_toward == "-y":
            interior = (xm, y1 - (y1 - y0) * 0.75, z0 + (z1 - z0) * 0.25)
            raw_faces = [
                ("bottom", (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)),
                ("back", (x1, y0, z0), (x0, y0, z0), (x0, y0, z1)),
                ("slope", (x0, y1, z0), (x1, y1, z0), (x1, y0, z1)),
                ("west", (x0, y0, z0), (x0, y1, z0), (x0, y0, z1)),
                ("east", (x1, y0, z1), (x1, y1, z0), (x1, y0, z0)),
            ]
        else:
            raise ValueError(f"Unsupported ascend_toward direction: {ascend_toward!r}")

        sides: list[Side] = []
        for face_name, p1, p2, p3 in raw_faces:
            op1, op2, op3 = orient_plane_outward(p1, p2, p3, interior)
            u, v = default_uv_axes(plane_outward_normal(op1, op2, op3), scale=texture_scale)
            mat = slope_material if (face_name == "slope" and slope_material) else material
            sides.append(
                Side(
                    p1=op1,
                    p2=op2,
                    p3=op3,
                    material=mat,
                    uaxis=u,
                    vaxis=v,
                    lightmapscale=lightmapscale,
                )
            )
        return cls(sides=sides, label=label)


@dataclass(frozen=True, slots=True)
class Connection:
    """Ordered Hammer I/O output connection (`output -> target,input,param,delay,refire`)."""

    output: str
    target: str
    input_name: str
    param: str = ""
    delay: float = 0.0
    refire: int = -1

    def format_value(self) -> str:
        return f"{self.target},{self.input_name},{self.param},{_fmt_num(self.delay)},{self.refire}"


@dataclass(slots=True)
class Entity:
    """A point entity or brush entity in a VMF map."""

    classname: str
    properties: dict[str, str] = field(default_factory=dict)
    brushes: list[Brush] = field(default_factory=list)
    connections: list[Connection] = field(default_factory=list)
    side_refs: list[Side] = field(default_factory=list)
    entity_id: int = 0

    def add_connection(
        self,
        output: str,
        target: str,
        input_name: str,
        param: str = "",
        *,
        delay: float = 0.0,
        refire: int = -1,
    ) -> None:
        self.connections.append(
            Connection(
                output=output,
                target=target,
                input_name=input_name,
                param=param,
                delay=delay,
                refire=refire,
            )
        )


class VMFMap:
    """Complete Valve Map Format document (world brushes + point/brush entities)."""

    def __init__(
        self,
        *,
        skyname: str = "sky_badlands_01",
        detailvbsp: str = "detail_2fort.vbsp",
        detailmaterial: str = "detail/detailsprites_2fort",
    ) -> None:
        self.skyname = skyname
        self.world_brushes: list[Brush] = []
        self.entities: list[Entity] = []
        self.stair_specs: list[dict[str, Any]] = []
        self.custom_assets: list[Any] = []
        self.world_properties: dict[str, str] = {
            "mapversion": "1",
            "classname": "worldspawn",
            "detailmaterial": detailmaterial,
            "detailvbsp": detailvbsp,
            "maxpropscreenwidth": "-1",
            "skyname": skyname,
        }

    def add_world_brush(self, brush: Brush) -> Brush:
        self.world_brushes.append(brush)
        return brush

    def add_entity(self, entity: Entity) -> Entity:
        self.entities.append(entity)
        return entity

    def assign_ids(self) -> None:
        """Deterministically assign unique VMF IDs across world solids, sides, and entities."""
        next_id = 2  # ID 1 is reserved for worldspawn
        for brush in self.world_brushes:
            brush.solid_id = next_id
            next_id += 1
            for side in brush.sides:
                side.side_id = next_id
                next_id += 1
        for ent in self.entities:
            ent.entity_id = next_id
            next_id += 1
            for brush in ent.brushes:
                brush.solid_id = next_id
                next_id += 1
                for side in brush.sides:
                    side.side_id = next_id
                    next_id += 1
        # Resolve deferred side-ID references (e.g. info_overlay `sides`)
        for ent in self.entities:
            if ent.side_refs:
                ids = [str(s.side_id) for s in ent.side_refs if s.side_id > 0]
                if ids:
                    ent.properties["sides"] = " ".join(ids)

    def to_vmf_text(self) -> str:
        """Serialize the map into standard Valve Map Format (`.vmf`) text."""
        self.world_properties["skyname"] = self.skyname
        self.assign_ids()

        lines: list[str] = []
        _emit_block(
            lines,
            "versioninfo",
            [
                ("editorversion", "400"),
                ("editorbuild", "9000"),
                ("mapversion", "1"),
                ("formatversion", "100"),
                ("prefab", "0"),
            ],
        )
        _emit_block(lines, "visgroups", [])
        _emit_block(
            lines,
            "viewsettings",
            [
                ("bSnapToGrid", "1"),
                ("bShowGrid", "1"),
                ("bShowLogicalGrid", "0"),
                ("nGridSpacing", "16"),
                ("bShow3DGrid", "0"),
            ],
        )

        # World block
        lines.append("world")
        lines.append("{")
        lines.append('\t"id" "1"')
        for k, v in self.world_properties.items():
            if k == "id":
                continue
            lines.append(f'\t"{_escape_kv(k)}" "{_escape_kv(str(v))}"')
        for brush in self.world_brushes:
            _emit_brush(lines, brush, indent="\t")
        lines.append("}")

        # Entities
        for ent in self.entities:
            lines.append("entity")
            lines.append("{")
            lines.append(f'\t"id" "{ent.entity_id}"')
            lines.append(f'\t"classname" "{_escape_kv(ent.classname)}"')
            for k, v in ent.properties.items():
                if k in ("classname", "id"):
                    continue
                lines.append(f'\t"{_escape_kv(k)}" "{_escape_kv(str(v))}"')
            if ent.connections:
                lines.append("\tconnections")
                lines.append("\t{")
                for conn in ent.connections:
                    lines.append(
                        f'\t\t"{_escape_kv(conn.output)}" "{_escape_kv(conn.format_value())}"'
                    )
                lines.append("\t}")
            for brush in ent.brushes:
                _emit_brush(lines, brush, indent="\t")
            lines.append("}")

        _emit_block(lines, "cameras", [("activecamera", "-1")])
        _emit_block(lines, "cordon", [("mins", "(-1024 -1024 -1024)"), ("maxs", "(1024 1024 1024)"), ("active", "0")])

        return "\n".join(lines) + "\n"


def _emit_block(lines: list[str], name: str, kvs: list[tuple[str, str]]) -> None:
    lines.append(name)
    lines.append("{")
    for k, v in kvs:
        lines.append(f'\t"{_escape_kv(k)}" "{_escape_kv(v)}"')
    lines.append("}")


def _emit_brush(lines: list[str], brush: Brush, *, indent: str) -> None:
    lines.append(f"{indent}solid")
    lines.append(f"{indent}{{")
    lines.append(f'{indent}\t"id" "{brush.solid_id}"')
    for side in brush.sides:
        plane = f"({_fmt_vec3(side.p1)}) ({_fmt_vec3(side.p2)}) ({_fmt_vec3(side.p3)})"
        lines.append(f"{indent}\tside")
        lines.append(f"{indent}\t{{")
        lines.append(f'{indent}\t\t"id" "{side.side_id}"')
        lines.append(f'{indent}\t\t"plane" "{plane}"')
        lines.append(f'{indent}\t\t"material" "{_escape_kv(side.material)}"')
        lines.append(f'{indent}\t\t"uaxis" "{_escape_kv(side.uaxis)}"')
        lines.append(f'{indent}\t\t"vaxis" "{_escape_kv(side.vaxis)}"')
        lines.append(f'{indent}\t\t"rotation" "{_fmt_num(side.rotation)}"')
        lines.append(f'{indent}\t\t"lightmapscale" "{side.lightmapscale}"')
        lines.append(f'{indent}\t\t"smoothing_groups" "{side.smoothing_groups}"')
        if side.dispinfo is not None:
            _emit_dispinfo(lines, side.dispinfo, indent=f"{indent}\t\t")
        lines.append(f"{indent}\t}}")
    lines.append(f"{indent}}}")


def _emit_dispinfo(lines: list[str], disp: DispInfo, *, indent: str) -> None:
    n_verts = (1 << disp.power) + 1
    n_cells = 1 << disp.power
    lines.append(f"{indent}dispinfo")
    lines.append(f"{indent}{{")
    lines.append(f'{indent}\t"power" "{disp.power}"')
    lines.append(f'{indent}\t"startposition" "[{_fmt_vec3(disp.startposition)}]"')
    lines.append(f'{indent}\t"flags" "{disp.flags}"')
    lines.append(f'{indent}\t"elevation" "{_fmt_num(disp.elevation)}"')
    lines.append(f'{indent}\t"subdiv" "{disp.subdiv}"')

    lines.append(f"{indent}\tnormals")
    lines.append(f"{indent}\t{{")
    for r in range(n_verts):
        row = " ".join(_fmt_vec3(disp.normals[r][c]) for c in range(n_verts))
        lines.append(f'{indent}\t\t"row{r}" "{row}"')
    lines.append(f"{indent}\t}}")

    lines.append(f"{indent}\tdistances")
    lines.append(f"{indent}\t{{")
    for r in range(n_verts):
        row = " ".join(_fmt_num(disp.distances[r][c]) for c in range(n_verts))
        lines.append(f'{indent}\t\t"row{r}" "{row}"')
    lines.append(f"{indent}\t}}")

    lines.append(f"{indent}\toffsets")
    lines.append(f"{indent}\t{{")
    zero_row = " ".join("0 0 0" for _ in range(n_verts))
    for r in range(n_verts):
        lines.append(f'{indent}\t\t"row{r}" "{zero_row}"')
    lines.append(f"{indent}\t}}")

    lines.append(f"{indent}\toffset_normals")
    lines.append(f"{indent}\t{{")
    up_row = " ".join("0 0 1" for _ in range(n_verts))
    for r in range(n_verts):
        lines.append(f'{indent}\t\t"row{r}" "{up_row}"')
    lines.append(f"{indent}\t}}")

    lines.append(f"{indent}\talphas")
    lines.append(f"{indent}\t{{")
    for r in range(n_verts):
        if disp.alphas is not None:
            row = " ".join(_fmt_num(max(0.0, min(255.0, disp.alphas[r][c]))) for c in range(n_verts))
        else:
            row = " ".join("0" for _ in range(n_verts))
        lines.append(f'{indent}\t\t"row{r}" "{row}"')
    lines.append(f"{indent}\t}}")

    lines.append(f"{indent}\ttriangle_tags")
    lines.append(f"{indent}\t{{")
    tag_row = " ".join("9" for _ in range(n_cells * 2))
    for r in range(n_cells):
        lines.append(f'{indent}\t\t"row{r}" "{tag_row}"')
    lines.append(f"{indent}\t}}")

    lines.append(f"{indent}\tallowed_verts")
    lines.append(f"{indent}\t{{")
    lines.append(f'{indent}\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"')
    lines.append(f"{indent}\t}}")
    lines.append(f"{indent}}}")
