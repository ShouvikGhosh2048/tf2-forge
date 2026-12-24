"""Full binary parser and snag-risk analyzer for Valve Source / TF2 `.nav` meshes.

Parses TF2 `.nav` v16 (sub-version 2) files into exact 3D sloped quads, directional
connections, hiding spots, base + TF2-specific `CTFNavArea` attributes, and automatic
bot-navigation diagnostics (sliver areas, dead-ends, one-way drop traps, disconnected islands).
"""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tf2_forge.server.nav import NAV_MAGIC

NAV_BASE_ATTRS: tuple[tuple[int, str], ...] = (
    (0x00000001, "CROUCH"),
    (0x00000002, "JUMP"),
    (0x00000004, "PRECISE"),
    (0x00000008, "NO_JUMP"),
    (0x00000010, "STOP"),
    (0x00000020, "RUN"),
    (0x00000040, "WALK"),
    (0x00000080, "AVOID"),
    (0x00000100, "TRANSIENT"),
    (0x00000200, "DONT_HIDE"),
    (0x00000400, "STAND"),
    (0x00000800, "NO_HOSTAGES"),
    (0x00001000, "STAIRS"),
    (0x00002000, "NO_MERGE"),
    (0x00004000, "OBSTACLE_TOP"),
    (0x00008000, "CLIFF"),
)

# Valve TF2 `TFNavAttributeType` bitflags (sub_version == 2)
TF_NAV_ATTRS: tuple[tuple[int, str], ...] = (
    (0x00000001, "BLOCKED"),
    (0x00000002, "RED_SPAWN"),
    (0x00000004, "BLU_SPAWN"),
    (0x00000008, "SPAWN_EXIT"),
    (0x00000010, "AMMO"),
    (0x00000020, "HEALTH"),
    (0x00000040, "CONTROL_POINT"),
    (0x00000080, "BLU_SENTRY"),
    (0x00000100, "RED_SENTRY"),
    (0x00000200, "BLU_SETUP_GATE"),
    (0x00000400, "RED_SETUP_GATE"),
    (0x00000800, "BLOCKED_AFTER_CAP"),
    (0x00001000, "BLOCKED_UNTIL_CAP"),
    (0x00002000, "BLU_ONE_WAY_DOOR"),
    (0x00004000, "RED_ONE_WAY_DOOR"),
    (0x00008000, "WITH_SECOND_POINT"),
    (0x00010000, "SNIPER_SPOT"),
    (0x00020000, "SENTRY_SPOT"),
    (0x00040000, "NO_SPAWNING"),
    (0x00080000, "RESCUE_CLOSET"),
    (0x00100000, "BOMB_DROP"),
    (0x00200000, "DOOR_NEVER_BLOCKS"),
    (0x00400000, "DOOR_ALWAYS_BLOCKS"),
    (0x00800000, "UNBLOCKABLE"),
    (0x01000000, "WITH_THIRD_POINT"),
    (0x02000000, "WITH_FOURTH_POINT"),
    (0x04000000, "WITH_FIFTH_POINT"),
)

_DIR_NAMES = ("N", "E", "S", "W")


def _decode_bitflags(bits: int, table: tuple[tuple[int, str], ...]) -> list[str]:
    return [name for mask, name in table if bits & mask]


@dataclass(slots=True)
class NavArea:
    """Single walkable `CNavArea` / `CTFNavArea` quad with exact sloped corners."""

    area_id: int
    corners: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]  # NW, NE, SE, SW
    center: tuple[float, float, float]
    width: float
    depth: float
    area_hu2: float
    base_flags: int
    tf_flags: int
    attributes: list[str]
    connections: list[int]  # outgoing connected area IDs
    connection_dirs: dict[str, list[int]]
    place: str | None = None
    hiding_spot_count: int = 0
    snag_reasons: list[str] = field(default_factory=list)
    island_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.area_id,
            "corners": [[round(c[0], 2), round(c[1], 2), round(c[2], 2)] for c in self.corners],
            "center": [round(self.center[0], 2), round(self.center[1], 2), round(self.center[2], 2)],
            "width": round(self.width, 1),
            "depth": round(self.depth, 1),
            "area_hu2": round(self.area_hu2, 1),
            "attributes": list(self.attributes),
            "connections": list(self.connections),
            "place": self.place,
            "hiding_spots": self.hiding_spot_count,
            "snag_reasons": list(self.snag_reasons),
            "island_id": self.island_id,
        }


@dataclass(slots=True)
class NavLink:
    """Directed or bidirectional connection between two adjacent nav areas."""

    from_id: int
    to_id: int
    bidirectional: bool
    z_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.from_id,
            "to": self.to_id,
            "bidirectional": self.bidirectional,
            "z_delta": round(self.z_delta, 1),
        }


@dataclass(slots=True)
class NavMeshData:
    """Parsed TF2 `.nav` mesh with areas, deduplicated links, and navigation diagnostics."""

    path: Path
    version: int
    sub_version: int | None
    save_bsp_size: int | None
    is_analyzed: bool | None
    places: list[str]
    areas: list[NavArea]
    links: list[NavLink]
    island_count: int
    snag_count: int
    one_way_link_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "version": self.version,
            "sub_version": self.sub_version,
            "save_bsp_size": self.save_bsp_size,
            "is_analyzed": self.is_analyzed,
            "area_count": len(self.areas),
            "link_count": len(self.links),
            "island_count": self.island_count,
            "snag_count": self.snag_count,
            "one_way_link_count": self.one_way_link_count,
            "areas": [a.to_dict() for a in self.areas],
            "links": [l.to_dict() for l in self.links],
        }


def parse_nav_mesh(nav_path: str | Path) -> NavMeshData:
    """Parse a full Source / TF2 `.nav` binary file into `NavMeshData`."""
    p = Path(nav_path)
    return parse_nav_mesh_bytes(p.read_bytes(), path=p)


def parse_nav_mesh_bytes(raw: bytes, *, path: str | Path = "<memory>.nav") -> NavMeshData:
    """Parse a full Source / TF2 `.nav` binary payload from bytes into `NavMeshData`."""
    p = Path(path)
    size = len(raw)
    pos = 0

    def _read(fmt: str) -> tuple[Any, ...]:
        nonlocal pos
        n = struct.calcsize(fmt)
        if pos + n > size:
            raise ValueError(f"Unexpected EOF in {p} at offset {pos} (need {n} bytes, total {size}).")
        out = struct.unpack_from(fmt, raw, pos)
        pos += n
        return out

    def _skip(n: int) -> None:
        nonlocal pos
        if pos + n > size:
            raise ValueError(f"Unexpected EOF in {p} at offset {pos} (need {n} bytes, total {size}).")
        pos += n

    (magic,) = _read("<I")
    if magic != NAV_MAGIC:
        raise ValueError(f"Invalid .nav magic in {p}: expected 0x{NAV_MAGIC:08X}, got 0x{magic:08X}.")

    (version,) = _read("<I")
    if version < 6 or version > 32:
        raise ValueError(f"Unsupported .nav version {version} in {p}.")

    sub_version: int | None = None
    if version >= 10:
        (sub_version,) = _read("<I")

    save_bsp_size: int | None = None
    if version >= 4:
        (save_bsp_size,) = _read("<I")

    is_analyzed: bool | None = None
    if version >= 14:
        (analyzed_b,) = _read("<B")
        is_analyzed = bool(analyzed_b)

    places: list[str] = []
    if version >= 5:
        (place_count,) = _read("<H")
        for _ in range(place_count):
            (name_len,) = _read("<H")
            if pos + name_len > size:
                raise ValueError(f"Truncated place string in {p} at offset {pos}.")
            name_bytes = raw[pos : pos + name_len]
            pos += name_len
            places.append(name_bytes.split(b"\x00", 1)[0].decode("utf-8", errors="replace"))
        if version > 11:
            _read("<B")  # has_unnamed_areas

    (area_count,) = _read("<I")
    areas: list[NavArea] = []

    for _ in range(area_count):
        (area_id,) = _read("<I")
        if version <= 8:
            (base_flags,) = _read("<B")
        elif version < 13:
            (base_flags,) = _read("<H")
        else:
            (base_flags,) = _read("<I")

        nw_x, nw_y, nw_z = _read("<3f")
        se_x, se_y, se_z = _read("<3f")
        (ne_z, sw_z) = _read("<2f")

        conn_dirs: dict[str, list[int]] = {}
        all_conns: list[int] = []
        for dir_name in _DIR_NAMES:
            (cnt,) = _read("<I")
            if cnt > 0:
                targets = list(_read(f"<{cnt}I"))
            else:
                targets = []
            conn_dirs[dir_name] = targets
            all_conns.extend(targets)

        # Hiding spots
        (hiding_count,) = _read("<B")
        if hiding_count:
            # Each spot: uint32 id + 3*float pos + uint8 flags = 17 bytes
            _skip(hiding_count * 17)

        # Pre-v15 approach areas
        if version < 15:
            (approach_count,) = _read("<B")
            if approach_count:
                _skip(approach_count * 14)

        # Encounter paths
        (encounter_count,) = _read("<I")
        for _ in range(encounter_count):
            _read("<IBIB")
            (spot_cnt,) = _read("<B")
            if spot_cnt:
                _skip(spot_cnt * 5)

        (place_id,) = _read("<H")
        place = places[place_id - 1] if 0 < place_id <= len(places) else None

        # Ladders (UP / DOWN)
        if version >= 7:
            for _ in range(2):
                (ladder_cnt,) = _read("<I")
                if ladder_cnt:
                    _skip(ladder_cnt * 4)

        # Earliest occupy time (2 teams)
        if version >= 8:
            _skip(8)

        # Light intensity (4 corners)
        if version >= 11:
            _skip(16)

        # Visible areas (v16+)
        if version >= 16:
            (vis_cnt,) = _read("<I")
            if vis_cnt:
                _skip(vis_cnt * 5)
            _skip(4)  # inherit_visibility_from_area_id

        # TF2 CTFNavArea custom data (sub_version == 2)
        tf_flags = 0
        if sub_version == 2:
            (tf_flags,) = _read("<I")

        corners = (
            (nw_x, nw_y, nw_z),
            (se_x, nw_y, ne_z),
            (se_x, se_y, se_z),
            (nw_x, se_y, sw_z),
        )
        width = abs(se_x - nw_x)
        depth = abs(se_y - nw_y)
        cx = (nw_x + se_x) * 0.5
        cy = (nw_y + se_y) * 0.5
        cz = (nw_z + ne_z + se_z + sw_z) * 0.25

        attrs = _decode_bitflags(tf_flags, TF_NAV_ATTRS)
        for base_attr in _decode_bitflags(base_flags, NAV_BASE_ATTRS):
            if base_attr not in attrs:
                attrs.append(base_attr)

        areas.append(
            NavArea(
                area_id=area_id,
                corners=corners,
                center=(cx, cy, cz),
                width=width,
                depth=depth,
                area_hu2=width * depth,
                base_flags=base_flags,
                tf_flags=tf_flags,
                attributes=attrs,
                connections=list(dict.fromkeys(all_conns)),
                connection_dirs=conn_dirs,
                place=place,
                hiding_spot_count=hiding_count,
            )
        )

    # Build deduplicated link list & reverse adjacency for snag analysis
    by_id = {a.area_id: a for a in areas}
    outgoing_map = {a.area_id: set(a.connections) for a in areas}
    incoming_map: dict[int, set[int]] = {a.area_id: set() for a in areas}
    for a in areas:
        for dst in a.connections:
            if dst in incoming_map and dst != a.area_id:
                incoming_map[dst].add(a.area_id)

    links: list[NavLink] = []
    seen_pairs: set[tuple[int, int]] = set()
    one_way_count = 0
    for a in areas:
        for dst in a.connections:
            if dst not in by_id or dst == a.area_id:
                continue
            is_bi = a.area_id in outgoing_map.get(dst, set())
            pair_key = (min(a.area_id, dst), max(a.area_id, dst)) if is_bi else (a.area_id, dst)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            z_delta = by_id[dst].center[2] - a.center[2]
            links.append(NavLink(from_id=a.area_id, to_id=dst, bidirectional=is_bi, z_delta=z_delta))
            if not is_bi:
                one_way_count += 1

    # Connected components (undirected) to spot disconnected islands
    visited: set[int] = set()
    components: list[list[int]] = []
    for a in areas:
        if a.area_id in visited:
            continue
        comp: list[int] = []
        q: deque[int] = deque([a.area_id])
        visited.add(a.area_id)
        while q:
            cur = q.popleft()
            comp.append(cur)
            neighbors = outgoing_map.get(cur, set()) | incoming_map.get(cur, set())
            for nb in neighbors:
                if nb in by_id and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        components.append(comp)
    components.sort(key=len, reverse=True)
    for idx, comp in enumerate(components):
        for aid in comp:
            by_id[aid].island_id = idx

    # Automatic bot snag-risk heuristics (useful for spotting why tf_bot stalls!)
    snag_count = 0
    for a in areas:
        reasons: list[str] = []
        min_dim = min(a.width, a.depth)
        out_count = len([c for c in a.connections if c in by_id and c != a.area_id])
        in_count = len(incoming_map[a.area_id])

        if a.island_id > 0:
            reasons.append("DISCONNECTED_ISLAND")
        if out_count == 0 and in_count > 0:
            reasons.append("ONE_WAY_TRAP")
        elif out_count == 0 and in_count == 0:
            reasons.append("ISOLATED_QUAD")
        if min_dim < 18.0:
            reasons.append(f"NARROW_SLIVER ({min_dim:.0f} HU < 18 HU)")
        elif a.area_hu2 < 450.0 and "STAIRS" not in a.attributes:
            reasons.append(f"TINY_AREA ({a.area_hu2:.0f} HU^2)")
        # Steep drop / step check
        max_z_span = max(c[2] for c in a.corners) - min(c[2] for c in a.corners)
        if max_z_span > 56.0 and min_dim > 0 and (max_z_span / max(a.width, a.depth)) > 0.95:
            reasons.append(f"STEEP_SLOPE ({max_z_span:.0f} HU rise)")

        if reasons:
            a.snag_reasons = reasons
            if "STUCK_RISK" not in a.attributes:
                a.attributes.append("STUCK_RISK")
            snag_count += 1

    return NavMeshData(
        path=p,
        version=version,
        sub_version=sub_version,
        save_bsp_size=save_bsp_size,
        is_analyzed=is_analyzed,
        places=places,
        areas=areas,
        links=links,
        island_count=len(components),
        snag_count=snag_count,
        one_way_link_count=one_way_count,
    )
