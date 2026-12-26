"""Reusable displacement heightfield & out-of-bounds clip helper for TF2 maps.

Evaluates a user-supplied `height_fn(x, y)` on a regular lattice, queries exact displacement
triangles (matching VBSP quad triangulation), emits sewn `power=2`/`power=3` displacement tiles,
and merges an explicit out-of-bounds mask into minimal rectangular `TOOLS/TOOLSPLAYERCLIP` boxes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from tf2_forge.maps.builder import MapBuilder
from tf2_forge.maps.kit import add_playerclip


class Heightfield:
    """Lattice-backed terrain heightfield with exact triangle queries and sewn displacement emit."""

    def __init__(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        height_fn: Callable[[float, float], float],
        step: float = 32.0,
        base_z: float = -512.0,
    ) -> None:
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Heightfield bounds must satisfy x1>x0 and y1>y0, got ({x0},{y0})..({x1},{y1}).")
        if step <= 0.0:
            raise ValueError(f"Heightfield step must be positive, got {step}.")
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.step = float(step)
        self.base_z = float(base_z)
        self.nx = max(2, int(round((self.x1 - self.x0) / self.step)) + 1)
        self.ny = max(2, int(round((self.y1 - self.y0) / self.step)) + 1)
        self._grid: list[list[float]] = [
            [float(height_fn(self.x0 + i * self.step, self.y0 + j * self.step)) for j in range(self.ny)]
            for i in range(self.nx)
        ]
        # Populated by emit() so height() matches the exact emitted displacement tessellation
        # (including power=2/power=3/power=4 per-tile vertex grids and partial edge tiles).
        self._emit_tile_size: float | None = None
        self._emitted_tiles: dict[tuple[int, int], tuple[float, float, float, float, int, list[list[float]]]] = {}

    def _lattice_height(self, x: float, y: float) -> float:
        """Height interpolated on the underlying lattice with Source's alternating diagonal parity."""
        fx = max(0.0, min(self.nx - 1.000001, (float(x) - self.x0) / self.step))
        fy = max(0.0, min(self.ny - 1.000001, (float(y) - self.y0) / self.step))
        i, j = int(fx), int(fy)
        u, v = fx - i, fy - j
        g = self._grid
        z00 = g[i][j]
        z10 = g[i + 1][j]
        z01 = g[i][j + 1]
        z11 = g[i + 1][j + 1]
        if ((i + j) & 1) == 0:
            if u >= v:
                return z00 + u * (z10 - z00) + v * (z11 - z10)
            return z00 + v * (z01 - z00) + u * (z11 - z01)
        if u + v <= 1.0:
            return z00 + u * (z10 - z00) + v * (z01 - z00)
        return z11 + (1.0 - u) * (z01 - z11) + (1.0 - v) * (z10 - z11)

    @staticmethod
    def _sample_emitted_tile(
        tile: tuple[float, float, float, float, int, list[list[float]]],
        x: float,
        y: float,
    ) -> float:
        tx, ty, tx1, ty1, n_cells, z_grid = tile
        dx = tx1 - tx
        dy = ty1 - ty
        fc = max(0.0, min(n_cells - 1e-6, ((x - tx) / dx) * n_cells))
        fr = max(0.0, min(n_cells - 1e-6, ((y - ty) / dy) * n_cells))
        c, r = int(fc), int(fr)
        uc, ur = fc - c, fr - r
        z00 = z_grid[r][c]
        z10 = z_grid[r + 1][c]
        z01 = z_grid[r][c + 1]
        z11 = z_grid[r + 1][c + 1]
        # Exact match to Source/render.py/geo_math alternating quad diagonal by cell parity (r + c) & 1.
        if ((r + c) & 1) == 0:
            # Diagonal p00 -> p11
            if ur >= uc:
                return z00 + ur * (z10 - z00) + uc * (z11 - z10)
            return z00 + uc * (z01 - z00) + ur * (z11 - z01)
        # Diagonal p10 -> p01 (ur + uc == 1)
        if ur + uc <= 1.0:
            return z00 + ur * (z10 - z00) + uc * (z01 - z00)
        return z11 + (1.0 - ur) * (z01 - z11) + (1.0 - uc) * (z10 - z11)

    def height(self, x: float, y: float) -> float:
        """Exact height matching the emitted displacement tessellation (or lattice before emit())."""
        fx_w, fy_w = float(x), float(y)
        if self._emitted_tiles and self._emit_tile_size is not None:
            ts = self._emit_tile_size
            tix = int(math.floor((fx_w - self.x0) / ts))
            tiy = int(math.floor((fy_w - self.y0) / ts))
            for ox in (0, -1):
                for oy in (0, -1):
                    tile = self._emitted_tiles.get((tix + ox, tiy + oy))
                    if tile is None:
                        continue
                    tx, ty, tx1, ty1, _, _ = tile
                    if tx - 1e-6 <= fx_w <= tx1 + 1e-6 and ty - 1e-6 <= fy_w <= ty1 + 1e-6:
                        return self._sample_emitted_tile(tile, fx_w, fy_w)
        return self._lattice_height(fx_w, fy_w)

    def at(self, x: float, y: float) -> float:
        """Alias for :meth:`height`."""
        return self.height(x, y)

    def slope(self, x: float, y: float) -> float:
        """Approximate horizontal gradient magnitude `|grad z|` at `(x, y)`."""
        d = self.step
        dzx = (self.height(x + d, y) - self.height(x - d, y)) / (2.0 * d)
        dzy = (self.height(x, y + d) - self.height(x, y - d)) / (2.0 * d)
        return math.hypot(dzx, dzy)

    def min_around(self, x: float, y: float, radius: float) -> float:
        """Minimum terrain height across a 3x3 sample box of half-width `radius` around `(x, y)`."""
        return min(
            self.height(x + dx, y + dy)
            for dx in (-radius, 0.0, radius)
            for dy in (-radius, 0.0, radius)
        )

    def emit(
        self,
        builder: MapBuilder,
        *,
        material: str = "NATURE/BLENDROCKGROUNDWALLSNOW",
        tile_size: float = 256.0,
        alpha_fn: Callable[[float, float], float] | None = None,
        material_fn: Callable[[float, float, float, float], str] | None = None,
        power_fn: Callable[[float, float, float, float], int] | None = None,
        lightmapscale_fn: Callable[[float, float, float, float], int] | None = None,
        tile_mask: Callable[[float, float, float, float], bool] | None = None,
        label: str = "terrain",
    ) -> int:
        """Emit sewn displacement tiles over the heightfield bounds. Returns number of tiles emitted.

        After calling ``emit()``, :meth:`height` queries the exact emitted displacement tessellation
        (matching each tile's ``power`` and Source's alternating diagonal parity).
        """
        if tile_size <= 0.0:
            raise ValueError(f"tile_size must be positive, got {tile_size}.")
        self._emit_tile_size = float(tile_size)
        self._emitted_tiles = {}
        emitted = 0
        tx = self.x0
        tix = 0
        while tx < self.x1 - 1e-3:
            tx1 = min(self.x1, tx + tile_size)
            ty = self.y0
            tiy = 0
            while ty < self.y1 - 1e-3:
                ty1 = min(self.y1, ty + tile_size)
                if tile_mask is None or tile_mask(tx, ty, tx1, ty1):
                    mat = material_fn(tx, ty, tx1, ty1) if material_fn is not None else material
                    power = int(power_fn(tx, ty, tx1, ty1)) if power_fn is not None else 3
                    lms = int(lightmapscale_fn(tx, ty, tx1, ty1)) if lightmapscale_fn is not None else 16
                    builder.add_displacement_patch(
                        (tx, ty, self.base_z - 32.0),
                        (tx1, ty1, self.base_z),
                        mat,
                        height_fn=lambda x, y: self._lattice_height(x, y) - self.base_z,
                        alpha_fn=alpha_fn,
                        power=power,
                        lightmapscale=lms,
                        label=label,
                    )
                    n_cells = 1 << power
                    n_verts = n_cells + 1
                    z_grid = [
                        [
                            self._lattice_height(
                                tx + (c / n_cells) * (tx1 - tx),
                                ty + (r / n_cells) * (ty1 - ty),
                            )
                            for c in range(n_verts)
                        ]
                        for r in range(n_verts)
                    ]
                    self._emitted_tiles[(tix, tiy)] = (tx, ty, tx1, ty1, n_cells, z_grid)
                    emitted += 1
                ty = ty1
                tiy += 1
            tx = tx1
            tix += 1
        return emitted

    def emit_clips(
        self,
        builder: MapBuilder,
        oob_mask: Callable[[float, float], bool],
        *,
        cell_size: float = 64.0,
        z_min: float | None = None,
        z_max: float = 1792.0,
        label: str = "oob_clip",
    ) -> int:
        """Merge an explicit out-of-bounds `(x, y) -> bool` mask into minimal `TOOLS/TOOLSPLAYERCLIP` boxes.

        Pass only truly out-of-bounds cliffs/edges in `oob_mask` — never clip playable roofs.
        """
        if cell_size <= 0.0:
            raise ValueError(f"cell_size must be positive, got {cell_size}.")
        lo_z = self.base_z if z_min is None else float(z_min)
        hi_z = float(z_max)
        if hi_z <= lo_z:
            raise ValueError(f"z_max ({hi_z}) must exceed z_min ({lo_z}).")

        nx = max(1, int(math.ceil((self.x1 - self.x0) / cell_size)))
        ny = max(1, int(math.ceil((self.y1 - self.y0) / cell_size)))
        cells: set[tuple[int, int]] = set()
        for ix in range(nx):
            cx = self.x0 + (ix + 0.5) * cell_size
            for iy in range(ny):
                cy = self.y0 + (iy + 0.5) * cell_size
                if oob_mask(cx, cy):
                    cells.add((ix, iy))

        count = 0
        while cells:
            ix0, iy0 = min(cells)
            iy1 = iy0
            while (ix0, iy1 + 1) in cells:
                iy1 += 1
            ix1 = ix0
            while all((ix1 + 1, iy) in cells for iy in range(iy0, iy1 + 1)):
                ix1 += 1
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    cells.discard((ix, iy))
            add_playerclip(
                builder,
                (self.x0 + ix0 * cell_size, self.y0 + iy0 * cell_size, lo_z),
                (min(self.x1, self.x0 + (ix1 + 1) * cell_size), min(self.y1, self.y0 + (iy1 + 1) * cell_size), hi_z),
                label=label,
            )
            count += 1
        return count


def scatter_forest(
    builder: MapBuilder,
    bounds: tuple[float, float, float, float],
    mask: Callable[[float, float], bool],
    height_fn: Callable[[float, float], float],
    *,
    models: Sequence[tuple[str, float]] = (
        ("models/props_foliage/tree_pine_extrasmall_snow.mdl", 0.55),
        ("models/props_foliage/tree_pine_small_snow.mdl", 0.35),
        ("models/props_foliage/tree_pine_huge_snow.mdl", 0.10),
    ),
    spacing: float = 180.0,
    max_count: int = 240,
    attempts: int = 6000,
    seed: int = 42,
    sink: float = 10.0,
    solid_fn: Callable[[float, float], int] | None = None,
) -> list[Any]:
    """Deterministically scatter foliage props inside `bounds` wherever `mask(x, y)` is True."""
    import random

    x0, y0, x1, y1 = bounds
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid scatter_forest bounds: {bounds!r}")
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}.")
    if not models:
        raise ValueError("models must be non-empty.")

    rng = random.Random(seed)
    mdl_names = [m for m, _ in models]
    mdl_weights = [float(w) for _, w in models]
    min_d2 = spacing * spacing
    placed_xy: list[tuple[float, float]] = []
    props: list[Any] = []

    for _ in range(attempts):
        if len(props) >= max_count:
            break
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        if not mask(x, y):
            continue
        if any((x - px) ** 2 + (y - py) ** 2 < min_d2 for px, py in placed_xy):
            continue
        mdl = rng.choices(mdl_names, weights=mdl_weights, k=1)[0]
        z = float(height_fn(x, y)) - sink
        solid = int(solid_fn(x, y)) if solid_fn is not None else 6
        props.append(builder.add_prop(mdl, (round(x, 1), round(y, 1), round(z, 1)), angles=(0.0, rng.uniform(0.0, 360.0), 0.0), solid=solid))
        placed_xy.append((x, y))

    return props
