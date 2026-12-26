"""BSP custom asset packer (`bspzip.exe`).

Packs compiled custom materials, skyboxes, models, and scripts from a build-local synthetic
game directory into a compiled `.bsp`, writing to a temp output and replacing atomically.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from tf2_forge.config import TF2Install
from tf2_forge.maps.validate import Diagnostic

_PACKABLE_ROOTS = ("materials", "models", "sound", "scripts", "particles")


def collect_pack_files(game_dir: Path) -> list[tuple[str, Path]]:
    """Collect `(virtual_rel_path, abs_disk_path)` pairs for all packable assets under `game_dir`."""
    root = Path(game_dir).resolve()
    pairs: list[tuple[str, Path]] = []
    for sub in _PACKABLE_ROOTS:
        sub_dir = root / sub
        if not sub_dir.is_dir():
            continue
        for f in sorted(sub_dir.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(root).as_posix()
            pairs.append((rel, f.resolve()))
    return pairs


def pack_bsp(
    bsp_path: Path,
    game_dir: Path,
    install: TF2Install,
    *,
    log_path: Path | None = None,
    timeout: float = 120.0,
) -> tuple[bool, list[str], float, list[Diagnostic], int]:
    """Pack custom assets from `game_dir` into `bsp_path` via `bspzip.exe`.

    Returns `(ok, command, elapsed_seconds, diagnostics, packed_count)`.
    Note: `bspzip.exe` requires `-game <dir>` BEFORE `-addlist` and absolute disk paths.
    """
    t0 = time.perf_counter()
    bsp = Path(bsp_path).resolve()
    gdir = Path(game_dir).resolve()
    diags: list[Diagnostic] = []

    pairs = collect_pack_files(gdir)
    if not pairs:
        return True, [], time.perf_counter() - t0, diags, 0

    bspzip = install.tool_path("bspzip")
    if bspzip is None:
        diags.append(
            Diagnostic(
                code="TOOL_MISSING",
                severity="error",
                stage="pack",
                message=f"bspzip.exe not found under {install.bin_dir}.",
            )
        )
        return False, [], time.perf_counter() - t0, diags, 0

    pack_list_path = bsp.with_name(f"{bsp.stem}_packlist.txt")
    tmp_bsp = bsp.with_name(f"{bsp.stem}_packed_tmp.bsp")
    list_lines: list[str] = []
    for rel, disk in pairs:
        list_lines.append(rel)
        list_lines.append(str(disk))
    pack_list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

    cmd = [
        str(bspzip),
        "-game",
        str(gdir),
        "-addlist",
        str(bsp),
        str(pack_list_path.resolve()),
        str(tmp_bsp.resolve()),
    ]
    try:
        proc = subprocess.run(cmd, cwd=str(bsp.parent), capture_output=True, text=True, timeout=timeout, check=False)
        output = (proc.stdout or "") + (proc.stderr or "")
        if log_path is not None:
            log_path.write_text(output, encoding="utf-8")
        if proc.returncode != 0 or not tmp_bsp.is_file() or tmp_bsp.stat().st_size == 0:
            if tmp_bsp.exists():
                try:
                    tmp_bsp.unlink()
                except OSError:
                    pass
            diags.append(
                Diagnostic(
                    code="PACK_BSPZIP_FAILED",
                    severity="error",
                    stage="pack",
                    message=f"bspzip exited with code {proc.returncode}: {output.strip()[-300:]}",
                )
            )
            return False, cmd, time.perf_counter() - t0, diags, 0
        os.replace(tmp_bsp, bsp)
        return True, cmd, time.perf_counter() - t0, diags, len(pairs)
    except subprocess.TimeoutExpired:
        if tmp_bsp.exists():
            try:
                tmp_bsp.unlink()
            except OSError:
                pass
        diags.append(
            Diagnostic(
                code="PACK_TIMEOUT",
                severity="error",
                stage="pack",
                message=f"bspzip timed out after {timeout:.0f}s.",
            )
        )
        return False, cmd, time.perf_counter() - t0, diags, 0
