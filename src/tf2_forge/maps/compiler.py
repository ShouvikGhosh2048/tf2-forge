"""Clean-directory TF2 map compiler pipeline (`vbsp` -> `vvis` -> `vrad`)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from tf2_forge.assets import AssetCatalog
from tf2_forge.config import TF2Install
from tf2_forge.maps.builder import load_map_script
from tf2_forge.maps.validate import (
    Diagnostic,
    validate_vmf_assets,
    validate_vmf_file_assets,
    validate_vmf_structure,
)

CompileProfile = Literal["draft", "fast", "final"]

_LEAK_LINE_RE = re.compile(r"\*\*\*\*\s*leaked\s*\*\*\*\*", re.IGNORECASE)
_LEAK_ENTITY_RE = re.compile(
    r"Entity\s+(\S+)\s+\((-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\)\s+leaked!",
    re.IGNORECASE,
)
_FATAL_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "COMPILE_BRUSH_BOUNDS",
        re.compile(r"bounds out of range|MAX_MAP_", re.IGNORECASE),
        "Reduce map coordinates/brush count within Source Hammer limits (+/-16384 HU).",
    ),
    (
        "COMPILE_LOAD_ERROR",
        re.compile(r"Error opening|Can't open|Unable to find gameinfo\.txt", re.IGNORECASE),
        "Verify the TF2 install path and that the VMF path is readable.",
    ),
]


@dataclass(frozen=True, slots=True)
class StageResult:
    """Execution result for a single Source compiler stage (`vbsp`, `vvis`, `vrad`)."""

    name: str
    command: list[str]
    returncode: int | None
    elapsed_seconds: float
    log_path: Path
    timed_out: bool = False
    ok: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command,
            "returncode": self.returncode,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "log_path": str(self.log_path),
            "timed_out": self.timed_out,
            "ok": self.ok,
        }


@dataclass(slots=True)
class CompileResult:
    """Structured result for a full map build (`.py`/`.vmf` -> `.bsp`)."""

    map_name: str
    source_path: Path
    profile: CompileProfile
    build_dir: Path
    vmf_path: Path
    bsp_path: Path | None = None
    installed_bsp_path: Path | None = None
    ok: bool = False
    elapsed_seconds: float = 0.0
    stages: list[StageResult] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    leak_points: list[tuple[float, float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "map_name": self.map_name,
            "source_path": str(self.source_path),
            "profile": self.profile,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "artifacts": {
                "build_dir": str(self.build_dir),
                "vmf_path": str(self.vmf_path),
                "bsp_path": str(self.bsp_path) if self.bsp_path else None,
                "installed_bsp_path": str(self.installed_bsp_path) if self.installed_bsp_path else None,
            },
            "stages": [s.to_dict() for s in self.stages],
            "leak_points": [list(p) for p in self.leak_points],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def parse_lin_pointfile(lin_path: Path) -> list[tuple[float, float, float]]:
    """Parse a VBSP `.lin` leak pointfile into `(x, y, z)` coordinates."""
    points: list[tuple[float, float, float]] = []
    if not lin_path.is_file():
        return points
    for line in lin_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 3:
            try:
                points.append((round(float(parts[0]), 2), round(float(parts[1]), 2), round(float(parts[2]), 2)))
            except ValueError:
                continue
    return points


def _prepare_clean_build_dir(build_root: Path, map_name: str) -> Path:
    """Create a fresh per-map build directory so stale `.bsp`/`.lin` files never pollute runs."""
    build_dir = (build_root / map_name).resolve()
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    return build_dir


def _run_stage(
    name: str,
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout: float,
) -> tuple[StageResult, str]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        output = (proc.stdout or "") + (proc.stderr or "")
        log_path.write_text(output, encoding="utf-8")
        res = StageResult(
            name=name,
            command=cmd,
            returncode=proc.returncode,
            elapsed_seconds=elapsed,
            log_path=log_path,
            timed_out=False,
            ok=(proc.returncode == 0),
        )
        return res, output
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        out_parts = []
        if exc.stdout:
            out_parts.append(exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode("utf-8", "replace"))
        if exc.stderr:
            out_parts.append(exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode("utf-8", "replace"))
        output = "".join(out_parts) + f"\n[tf2-forge] Stage {name} timed out after {timeout}s.\n"
        log_path.write_text(output, encoding="utf-8")
        res = StageResult(
            name=name,
            command=cmd,
            returncode=None,
            elapsed_seconds=elapsed,
            log_path=log_path,
            timed_out=True,
            ok=False,
        )
        return res, output


def safe_install_bsp(
    src_bsp: Path,
    dest_bsp: Path,
    *,
    retries: int = 1,
    retry_delay: float = 0.25,
) -> Path:
    """Atomically install `src_bsp` to `dest_bsp` without truncating an existing locked file."""
    if not src_bsp.is_file():
        raise FileNotFoundError(f"Compiled BSP not found: {src_bsp}")
    if src_bsp.resolve() == dest_bsp.resolve():
        return dest_bsp

    dest_bsp.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_bsp.with_name(f"{dest_bsp.name}.forge_tmp")

    last_err: OSError | None = None
    attempts = max(1, retries)
    for attempt in range(attempts):
        try:
            shutil.copy2(src_bsp, tmp_path)
            os.replace(tmp_path, dest_bsp)
            return dest_bsp
        except OSError as exc:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if isinstance(exc, PermissionError):
                last_err = exc
                if attempt + 1 < attempts:
                    time.sleep(retry_delay)
                continue
            raise

    assert last_err is not None
    raise last_err


def compile_map(
    source_path: str | Path,
    install: TF2Install,
    *,
    build_root: str | Path = Path("build"),
    profile: CompileProfile = "fast",
    check_assets: bool = False,
    install_to_tf: bool = False,
    timeout_seconds: float | None = None,
    catalog: AssetCatalog | None = None,
    custom_assets: Sequence[Any] | None = None,
    staged_game_dir: Path | None = None,
) -> CompileResult:
    """Compile a Python map script (`def build() -> VMFMap`) or raw `.vmf` into a `.bsp`.

    Always compiles in a freshly wiped `build_root/<map_name>` directory so stale
    `.bsp` or `.lin` artifacts can never produce false positives or false negatives.
    """
    t_total = time.perf_counter()
    src = Path(source_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Map source not found: {src}")

    if profile not in ("draft", "fast", "final"):
        raise ValueError(f"Unsupported compile profile {profile!r}; expected 'draft', 'fast', or 'final'.")

    suffix = src.suffix.lower()
    if suffix not in (".py", ".vmf"):
        raise ValueError(f"Unsupported map source {src.name!r}; expected a .py script or .vmf file.")

    map_name = src.stem
    target_build_dir = (Path(build_root) / map_name).resolve()
    if target_build_dir == src or target_build_dir in src.parents:
        raise ValueError(
            f"Refusing to clean build directory {target_build_dir} because source file {src} is inside it. "
            "Copy the file outside build/ (e.g. maps/) or pass a different --build-dir."
        )
    build_dir = _prepare_clean_build_dir(Path(build_root), map_name)
    vmf_path = build_dir / f"{map_name}.vmf"
    result = CompileResult(
        map_name=map_name,
        source_path=src,
        profile=profile,
        build_dir=build_dir,
        vmf_path=vmf_path,
    )

    # 1. Produce / copy VMF + build custom assets (if any) + run structural/asset validation
    active_custom_assets: list[Any] = list(custom_assets or ())
    active_game_dir: Path | None = Path(staged_game_dir).resolve() if staged_game_dir is not None else None

    if suffix == ".py":
        vmf = load_map_script(src)
        if not active_custom_assets and vmf.custom_assets:
            active_custom_assets = list(vmf.custom_assets)
    else:
        vmf = None

    stage_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else (600.0 if profile == "final" else (300.0 if profile == "fast" else 120.0))
    )

    if active_custom_assets and active_game_dir is None:
        from tf2_forge.maps.content import build_custom_content

        content_res = build_custom_content(active_custom_assets, build_dir / "_content", install, timeout=stage_timeout)
        result.diagnostics.extend(content_res.diagnostics)
        if not content_res.ok:
            result.ok = False
            result.elapsed_seconds = time.perf_counter() - t_total
            return result
        active_game_dir = content_res.game_dir

    if vmf is not None:
        struct_diags = validate_vmf_structure(vmf)
        result.diagnostics.extend(struct_diags)
        if check_assets:
            cat = catalog if catalog is not None else AssetCatalog.from_install(install)
            if active_game_dir is not None:
                cat = cat.overlay_directory(active_game_dir)
            result.diagnostics.extend(validate_vmf_assets(vmf, cat))
        vmf_path.write_text(vmf.to_vmf_text(), encoding="utf-8")
    else:
        shutil.copy2(src, vmf_path)
        if check_assets:
            cat = catalog if catalog is not None else AssetCatalog.from_install(install)
            if active_game_dir is not None:
                cat = cat.overlay_directory(active_game_dir)
            result.diagnostics.extend(validate_vmf_file_assets(vmf_path, cat))

    # Fail fast before spawning compilers if structural or asset errors exist
    if any(d.severity == "error" for d in result.diagnostics):
        result.ok = False
        result.elapsed_seconds = time.perf_counter() - t_total
        return result

    # 2. Resolve compiler binaries
    vbsp = install.tool_path("vbsp")
    vvis = install.tool_path("vvis")
    vrad = install.tool_path("vrad")
    if vbsp is None:
        result.diagnostics.append(
            Diagnostic(
                code="TOOL_MISSING",
                severity="error",
                stage="vbsp",
                message=f"vbsp.exe not found under {install.bin_dir}.",
                next_action="Verify your Team Fortress 2 installation with `tf2-forge env`.",
            )
        )
        result.elapsed_seconds = time.perf_counter() - t_total
        return result

    game_dir = str((active_game_dir if active_game_dir is not None else install.tf_dir).resolve())
    bsp_target = build_dir / f"{map_name}.bsp"
    lin_path = build_dir / f"{map_name}.lin"

    # 3. Stage 1: VBSP
    vbsp_cmd = [str(vbsp), "-game", game_dir, str(vmf_path)]
    vbsp_stage, vbsp_out = _run_stage(
        "vbsp",
        vbsp_cmd,
        cwd=build_dir,
        log_path=build_dir / "vbsp.log",
        timeout=stage_timeout,
    )
    result.stages.append(vbsp_stage)

    leaked = bool(_LEAK_LINE_RE.search(vbsp_out)) or lin_path.is_file()
    if leaked:
        pts = parse_lin_pointfile(lin_path)
        result.leak_points = pts
        ent_m = _LEAK_ENTITY_RE.search(vbsp_out)
        ent_note = (
            f" via {ent_m.group(1)} at ({ent_m.group(2)}, {ent_m.group(3)}, {ent_m.group(4)})"
            if ent_m
            else ""
        )
        summary_pts = f" (leaking entity near {pts[-1]}, void at {pts[0]})" if pts else ""
        result.diagnostics.append(
            Diagnostic(
                code="COMPILE_LEAK",
                severity="error",
                stage="vbsp",
                message=f"Map leaked into the void{ent_note}{summary_pts}. See {vbsp_stage.log_path}.",
                next_action="Ensure all entities are inside a sealed world-brush shell (e.g., builder.add_skybox_shell).",
            )
        )

    for code, pat, hint in _FATAL_PATTERNS:
        if pat.search(vbsp_out):
            result.diagnostics.append(
                Diagnostic(
                    code=code,
                    severity="error",
                    stage="vbsp",
                    message=f"VBSP reported a fatal error. See {vbsp_stage.log_path}.",
                    next_action=hint,
                )
            )

    if vbsp_stage.timed_out:
        result.diagnostics.append(
            Diagnostic(
                code="COMPILE_TIMEOUT",
                severity="error",
                stage="vbsp",
                message=f"VBSP timed out after {stage_timeout}s. See {vbsp_stage.log_path}.",
            )
        )
    elif not vbsp_stage.ok:
        result.diagnostics.append(
            Diagnostic(
                code="COMPILE_STAGE_FAILED",
                severity="error",
                stage="vbsp",
                message=f"VBSP exited with code {vbsp_stage.returncode}. See {vbsp_stage.log_path}.",
            )
        )

    if not bsp_target.is_file() or bsp_target.stat().st_size == 0:
        result.diagnostics.append(
            Diagnostic(
                code="COMPILE_NO_BSP",
                severity="error",
                stage="vbsp",
                message=f"VBSP did not produce a non-empty BSP at {bsp_target}. See {vbsp_stage.log_path}.",
            )
        )

    if any(d.severity == "error" for d in result.diagnostics):
        result.ok = False
        result.elapsed_seconds = time.perf_counter() - t_total
        return result

    # 4. Stage 2 & 3: VVIS and VRAD (skipped in `draft` profile)
    if profile in ("fast", "final"):
        if vvis is None or vrad is None:
            result.diagnostics.append(
                Diagnostic(
                    code="TOOL_MISSING",
                    severity="error",
                    stage="vvis" if vvis is None else "vrad",
                    message=f"Missing compiler binary in {install.bin_dir}.",
                    next_action="Run `tf2-forge env` to check available tools.",
                )
            )
            result.elapsed_seconds = time.perf_counter() - t_total
            return result

        vvis_cmd = [str(vvis), "-game", game_dir]
        if profile == "fast":
            vvis_cmd.append("-fast")
        vvis_cmd.append(str(bsp_target))

        vvis_stage, _ = _run_stage(
            "vvis",
            vvis_cmd,
            cwd=build_dir,
            log_path=build_dir / "vvis.log",
            timeout=stage_timeout,
        )
        result.stages.append(vvis_stage)
        if not vvis_stage.ok:
            result.diagnostics.append(
                Diagnostic(
                    code="COMPILE_TIMEOUT" if vvis_stage.timed_out else "COMPILE_STAGE_FAILED",
                    severity="error",
                    stage="vvis",
                    message=f"VVIS failed (rc={vvis_stage.returncode}). See {vvis_stage.log_path}.",
                )
            )
            result.elapsed_seconds = time.perf_counter() - t_total
            return result

        # VRAD: fast uses bounced LDR + static prop lighting (`-fast -bounce 2 -noextra -StaticPropLighting`);
        # final compiles both LDR & HDR with `-both -final`.
        vrad_cmd = [str(vrad), "-game", game_dir]
        if profile == "fast":
            vrad_cmd.extend(["-fast", "-bounce", "2", "-noextra", "-StaticPropLighting"])
        else:
            vrad_cmd.extend(["-both", "-final", "-StaticPropLighting", "-StaticPropPolys", "-TextureShadows"])
        vrad_cmd.append(str(bsp_target))

        vrad_stage, _ = _run_stage(
            "vrad",
            vrad_cmd,
            cwd=build_dir,
            log_path=build_dir / "vrad.log",
            timeout=stage_timeout,
        )
        result.stages.append(vrad_stage)
        if not vrad_stage.ok:
            result.diagnostics.append(
                Diagnostic(
                    code="COMPILE_TIMEOUT" if vrad_stage.timed_out else "COMPILE_STAGE_FAILED",
                    severity="error",
                    stage="vrad",
                    message=f"VRAD failed (rc={vrad_stage.returncode}). See {vrad_stage.log_path}.",
                )
            )
            result.elapsed_seconds = time.perf_counter() - t_total
            return result

    # 5. Pack custom assets into the compiled BSP in every profile (after VRAD when lit)
    if active_game_dir is not None:
        from tf2_forge.maps.pack import pack_bsp

        pack_log = build_dir / "pack.log"
        pack_ok, pack_cmd, pack_elapsed, pack_diags, packed_count = pack_bsp(
            bsp_target,
            active_game_dir,
            install,
            log_path=pack_log,
            timeout=stage_timeout,
        )
        result.diagnostics.extend(pack_diags)
        if packed_count > 0 or not pack_ok:
            result.stages.append(
                StageResult(
                    name="pack",
                    command=pack_cmd,
                    returncode=0 if pack_ok else 1,
                    elapsed_seconds=pack_elapsed,
                    log_path=pack_log,
                    ok=pack_ok,
                )
            )
        if not pack_ok:
            result.ok = False
            result.elapsed_seconds = time.perf_counter() - t_total
            return result

    result.bsp_path = bsp_target

    if install_to_tf:
        dest = install.maps_dir / f"{map_name}.bsp"
        try:
            result.installed_bsp_path = safe_install_bsp(bsp_target, dest)
        except PermissionError:
            result.diagnostics.append(
                Diagnostic(
                    code="INSTALL_BSP_LOCKED",
                    severity="error",
                    stage="install",
                    message=f"Cannot overwrite {dest} because TF2 currently has it open.",
                    next_action=f"Use `tf2-forge play {src}` to auto-disconnect & reload, or run `disconnect` in TF2 console.",
                )
            )
            result.elapsed_seconds = time.perf_counter() - t_total
            return result

    result.ok = True
    result.elapsed_seconds = time.perf_counter() - t_total
    return result
