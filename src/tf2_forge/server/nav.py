"""Automated TF2 `.nav` mesh header verifier and generation state machine.

Supports inspecting Valve Source `.nav` binary headers (`0xFEEDFACE`, version/sub-version,
saved BSP size staleness check, analyzed flag, place count, and area count) and driving
`nav_generate` end-to-end via either RCON (dedicated or `-usercon` listen server) or local
TF2 `-hijack` + `console.log` monitoring with backup/restore safety.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tf2_forge.config import TF2Install
from tf2_forge.maps.validate import Diagnostic
from tf2_forge.server.capture import (
    _ConsoleLogReader,
    _safe_unlink,
    _send_hijack_cfg,
    tf2_hijack_lock,
)
from tf2_forge.server.launcher import is_tf2_running, launch_or_reload_map
from tf2_forge.server.rcon import RCONClient, RCONError

NAV_MAGIC = 0xFEEDFACE

NavState = Literal[
    "init",
    "up_to_date",
    "preparing",
    "launching",
    "loading_map",
    "generating",
    "verifying",
    "done",
    "failed",
    "timeout",
]


@dataclass(frozen=True, slots=True)
class NavMeshInfo:
    """Header metadata parsed from a Source Engine `.nav` file."""

    path: Path
    file_size_bytes: int
    version: int
    sub_version: int | None
    save_bsp_size: int | None
    is_analyzed: bool | None
    place_count: int
    has_unnamed_areas: bool | None
    area_count: int

    def matches_bsp(self, bsp_path: Path) -> bool | None:
        """Return whether `save_bsp_size` matches `bsp_path` (None if unknown)."""
        if self.save_bsp_size is None or not bsp_path.is_file():
            return None
        return self.save_bsp_size == bsp_path.stat().st_size

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "file_size_bytes": self.file_size_bytes,
            "version": self.version,
            "sub_version": self.sub_version,
            "save_bsp_size": self.save_bsp_size,
            "is_analyzed": self.is_analyzed,
            "place_count": self.place_count,
            "has_unnamed_areas": self.has_unnamed_areas,
            "area_count": self.area_count,
        }


def inspect_nav_file(nav_path: str | Path) -> NavMeshInfo:
    """Parse and validate a Source Engine `.nav` binary header."""
    p = Path(nav_path)
    raw = p.read_bytes()
    file_size = len(raw)
    if file_size < 16:
        raise ValueError(f"Nav file {p} is too small ({file_size} bytes) to contain a valid header.")

    pos = 0

    def _read(fmt: str) -> tuple[Any, ...]:
        nonlocal pos
        size = struct.calcsize(fmt)
        if pos + size > file_size:
            raise ValueError(f"Truncated .nav header in {p} at offset {pos} (need {size} bytes).")
        val = struct.unpack_from(fmt, raw, pos)
        pos += size
        return val

    (magic,) = _read("<I")
    if magic != NAV_MAGIC:
        raise ValueError(f"Invalid .nav magic in {p}: expected 0x{NAV_MAGIC:08X}, got 0x{magic:08X}.")

    (version,) = _read("<I")
    if version < 1 or version > 32:
        raise ValueError(f"Unsupported .nav version {version} in {p}.")

    sub_version: int | None = None
    if version >= 10:
        (sub_version,) = _read("<I")

    save_bsp_size: int | None = None
    if version >= 4:
        (save_bsp_size,) = _read("<I")

    is_analyzed: bool | None = None
    if version >= 14:
        (analyzed_byte,) = _read("<B")
        is_analyzed = bool(analyzed_byte)

    place_count = 0
    has_unnamed_areas: bool | None = None
    if version >= 5:
        (place_count,) = _read("<H")
        for _ in range(place_count):
            (name_len,) = _read("<H")
            if pos + name_len > file_size:
                raise ValueError(f"Truncated place table entry in {p} at offset {pos}.")
            pos += name_len
        if version > 11:
            (unnamed_byte,) = _read("<B")
            has_unnamed_areas = bool(unnamed_byte)

    (area_count,) = _read("<I")

    return NavMeshInfo(
        path=p,
        file_size_bytes=file_size,
        version=version,
        sub_version=sub_version,
        save_bsp_size=save_bsp_size,
        is_analyzed=is_analyzed,
        place_count=place_count,
        has_unnamed_areas=has_unnamed_areas,
        area_count=area_count,
    )


@dataclass(slots=True)
class NavGenerateResult:
    """Structured result for automated `.nav` mesh generation."""

    ok: bool
    map_name: str
    state: NavState
    transport: str  # "hijack" | "rcon" | "none"
    nav_path: Path | None = None
    copied_to: Path | None = None
    nav_info: NavMeshInfo | None = None
    bsp_size_matches: bool | None = None
    state_history: list[str] = field(default_factory=list)
    observed_phases: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "map_name": self.map_name,
            "state": self.state,
            "transport": self.transport,
            "nav_path": str(self.nav_path) if self.nav_path else None,
            "copied_to": str(self.copied_to) if self.copied_to else None,
            "nav_info": self.nav_info.to_dict() if self.nav_info else None,
            "bsp_size_matches": self.bsp_size_matches,
            "state_history": list(self.state_history),
            "observed_phases": list(self.observed_phases),
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def _detect_console_phases(lines: list[str], seen: list[str]) -> str | None:
    """Scan console log lines for `nav_generate` progress markers and failure messages."""
    phase_markers = (
        ("sampling", ("sampling walkable space", "generating navigation mesh")),
        ("creating", ("creating navigation areas",)),
        ("connecting", ("connecting navigation areas", "merging navigation areas")),
        ("hiding_spots", ("computing hiding spots", "computing encounter")),
        ("analyzing", ("analyzing",)),
        ("saved", ("navigation map", "saved.")),
    )
    failure_markers = (
        "no valid walkable seed",
        "couldn't find any walkable",
        "could not save",
        "failed to save navigation",
        "can't nav_generate",
    )

    for raw in lines:
        low = raw.lower()
        for err_tok in failure_markers:
            if err_tok in low:
                return raw.strip()
        for phase, tokens in phase_markers:
            if all(t in low for t in tokens) if phase == "saved" else any(t in low for t in tokens):
                if phase not in seen:
                    seen.append(phase)
    return None


def _probe_hijack_ready(install: TF2Install, *, timeout: float = 3.0) -> bool:
    """Send an echo marker via `-hijack` and confirm TF2 echoed it into `console.log`."""
    log_path = install.tf_dir / "console.log"
    if not log_path.is_file():
        return False
    reader = _ConsoleLogReader(log_path)
    tok = f"FORGE_NAV_PING_{uuid.uuid4().hex[:8]}"
    cfg: Path | None = None
    try:
        cfg = _send_hijack_cfg(install, [f"echo {tok}"])
        deadline = time.monotonic() + max(0.5, timeout)
        while time.monotonic() < deadline:
            for line in reader.read_new_lines():
                if tok in line:
                    return True
            time.sleep(0.15)
        for line in reader.read_new_lines():
            if tok in line:
                return True
        return False
    except (subprocess.TimeoutExpired, OSError):
        return False
    finally:
        _safe_unlink(cfg)


def _wait_for_valid_nav_file(
    nav_path: Path,
    *,
    timeout: float,
    poll_interval: float = 0.5,
    reader: _ConsoleLogReader | None = None,
    observed_phases: list[str] | None = None,
    require_analyzed: bool = True,
) -> tuple[NavMeshInfo | None, str | None]:
    """Poll until `nav_path` is written, size-stable, and parses as a valid `.nav` file.

    Returns `(nav_info, error_message)`.
    """
    deadline = time.monotonic() + max(5.0, timeout)
    last_size = -1
    stable_ticks = 0
    phases = observed_phases if observed_phases is not None else []

    while time.monotonic() < deadline:
        if reader is not None:
            new_lines = reader.read_new_lines()
            if new_lines:
                err = _detect_console_phases(new_lines, phases)
                if err is not None:
                    return None, err

        if nav_path.is_file():
            try:
                cur_size = nav_path.stat().st_size
            except OSError:
                cur_size = 0
            if cur_size >= 16:
                if cur_size == last_size:
                    stable_ticks += 1
                else:
                    last_size = cur_size
                    stable_ticks = 0
                if stable_ticks >= 2:
                    try:
                        info = inspect_nav_file(nav_path)
                        if info.area_count > 0 and (not require_analyzed or info.is_analyzed is not False):
                            return info, None
                    except (OSError, ValueError):
                        pass

        time.sleep(poll_interval)

    # Final attempt right at deadline in case the file or failure message just finished writing.
    if reader is not None:
        new_lines = reader.read_new_lines()
        if new_lines:
            err = _detect_console_phases(new_lines, phases)
            if err is not None:
                return None, err
    if nav_path.is_file():
        try:
            info = inspect_nav_file(nav_path)
            if info.area_count > 0 and (not require_analyzed or info.is_analyzed is not False):
                return info, None
        except (OSError, ValueError):
            pass
    return None, None


def generate_nav_mesh(
    install: TF2Install,
    map_name: str,
    *,
    force: bool = False,
    incremental: bool = False,
    launch: bool = False,
    reload_map: bool = True,
    timeout: float = 180.0,
    launch_timeout: float = 45.0,
    copy_to: Path | None = None,
    rcon_host: str | None = None,
    rcon_port: int = 27015,
    rcon_password: str | None = None,
    maps_dir_override: Path | None = None,
) -> NavGenerateResult:
    """Run the automated `.nav` generation state machine for `map_name`.

    Transports:
    - RCON (when `rcon_host` and `rcon_password` are provided): issues `changelevel`
      and `nav_generate` over Source RCON and monitors `maps_dir / <map>.nav`.
    - Local TF2 `-hijack` (default): uses the running TF2 client (or launches it when
      `launch=True`), monitors `tf/console.log` phases and `tf/maps/<map>.nav`, and
      validates the resulting binary `.nav` header.

    Existing `.nav` files are safely backed up before regeneration and restored if
    generation fails or times out.
    """
    t0 = time.monotonic()
    use_rcon = rcon_host is not None and rcon_password is not None
    transport = "rcon" if use_rcon else "hijack"
    maps_dir = maps_dir_override if maps_dir_override is not None else install.maps_dir
    bsp_path = maps_dir / f"{map_name}.bsp"
    nav_path = maps_dir / f"{map_name}.nav"

    res = NavGenerateResult(
        ok=False,
        map_name=map_name,
        state="init",
        transport=transport,
        nav_path=nav_path,
        state_history=["init"],
    )

    def _transition(new_state: NavState) -> None:
        res.state = new_state
        res.state_history.append(new_state)

    if not bsp_path.is_file():
        _transition("failed")
        res.elapsed_seconds = time.monotonic() - t0
        res.diagnostics.append(
            Diagnostic(
                code="MAP_BSP_MISSING",
                severity="error",
                stage="nav",
                message=f"Map BSP not found at {bsp_path}.",
                next_action="Build and install the map first with `tf2-forge maps build <script> --install`.",
            )
        )
        return res

    # Fast path: skip regeneration if a valid, up-to-date .nav already exists and --force is not set.
    if not force and nav_path.is_file():
        try:
            existing = inspect_nav_file(nav_path)
            matches = existing.matches_bsp(bsp_path)
            if matches is True and existing.area_count > 0 and existing.is_analyzed is not False:
                _transition("up_to_date")
                res.ok = True
                res.nav_info = existing
                res.bsp_size_matches = True
                if copy_to is not None:
                    copy_to.parent.mkdir(parents=True, exist_ok=True)
                    if copy_to.resolve() != nav_path.resolve():
                        shutil.copy2(nav_path, copy_to)
                    res.copied_to = copy_to
                res.elapsed_seconds = time.monotonic() - t0
                return res
        except (OSError, ValueError):
            pass

    _transition("preparing")

    if use_rcon:
        return _generate_via_rcon(
            res=res,
            map_name=map_name,
            bsp_path=bsp_path,
            nav_path=nav_path,
            rcon_host=rcon_host or "127.0.0.1",
            rcon_port=rcon_port,
            rcon_password=rcon_password or "",
            incremental=incremental,
            reload_map=reload_map,
            timeout=timeout,
            copy_to=copy_to,
            t0=t0,
        )

    return _generate_via_hijack(
        install=install,
        res=res,
        map_name=map_name,
        bsp_path=bsp_path,
        nav_path=nav_path,
        incremental=incremental,
        launch=launch,
        reload_map=reload_map,
        timeout=timeout,
        launch_timeout=launch_timeout,
        copy_to=copy_to,
        t0=t0,
    )


def _backup_existing_nav(nav_path: Path) -> Path | None:
    """Move an existing `.nav` aside so we can detect a genuinely fresh write and restore on failure."""
    if not nav_path.is_file():
        return None
    backup = nav_path.with_name(f"{nav_path.name}.forge_bak_{uuid.uuid4().hex[:6]}")
    shutil.copy2(nav_path, backup)
    try:
        nav_path.unlink()
    except OSError:
        # If TF2 still holds a read handle, leave backup for cleanup and fall back.
        pass
    return backup


def _restore_or_cleanup_backup(nav_path: Path, backup: Path | None, *, succeeded: bool) -> None:
    if backup is None:
        return
    if succeeded:
        _safe_unlink(backup)
    elif backup.is_file():
        try:
            os.replace(backup, nav_path)
        except OSError:
            # Retain backup rather than deleting the user's last known-good .nav.
            pass


def _finalize_verified_nav(
    res: NavGenerateResult,
    *,
    info: NavMeshInfo,
    bsp_path: Path,
    nav_path: Path,
    copy_to: Path | None,
    t0: float,
) -> NavGenerateResult:
    res.state = "verifying"
    res.state_history.append("verifying")
    res.nav_info = info
    res.bsp_size_matches = info.matches_bsp(bsp_path)

    if res.bsp_size_matches is False:
        res.diagnostics.append(
            Diagnostic(
                code="NAV_BSP_SIZE_MISMATCH",
                severity="warning",
                stage="nav",
                message=(
                    f"Generated {nav_path.name} recorded BSP size {info.save_bsp_size}, "
                    f"which differs from {bsp_path.name} ({bsp_path.stat().st_size} bytes)."
                ),
            )
        )

    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        if copy_to.resolve() != nav_path.resolve():
            shutil.copy2(nav_path, copy_to)
        res.copied_to = copy_to

    res.state = "done"
    res.state_history.append("done")
    res.ok = True
    res.elapsed_seconds = time.monotonic() - t0
    return res


def _generate_via_rcon(
    *,
    res: NavGenerateResult,
    map_name: str,
    bsp_path: Path,
    nav_path: Path,
    rcon_host: str,
    rcon_port: int,
    rcon_password: str,
    incremental: bool,
    reload_map: bool,
    timeout: float,
    copy_to: Path | None,
    t0: float,
) -> NavGenerateResult:
    backup: Path | None = None
    succeeded = False
    try:
        with RCONClient(host=rcon_host, port=rcon_port, password=rcon_password, timeout=8.0) as client:
            status = client.get_status()
            if reload_map or (status.map_name or "").lower() != map_name.lower():
                res.state = "loading_map"
                res.state_history.append("loading_map")
                client.execute(f"changelevel {map_name}")
        # Allow changelevel to finish and re-open RCON.
        if res.state == "loading_map":
            load_deadline = time.monotonic() + 25.0
            loaded = False
            while time.monotonic() < load_deadline:
                time.sleep(0.8)
                try:
                    with RCONClient(host=rcon_host, port=rcon_port, password=rcon_password, timeout=3.0) as c2:
                        st = c2.get_status()
                        if (st.map_name or "").lower() == map_name.lower():
                            loaded = True
                            break
                except RCONError:
                    continue
            if not loaded:
                res.state = "failed"
                res.state_history.append("failed")
                res.elapsed_seconds = time.monotonic() - t0
                res.diagnostics.append(
                    Diagnostic(
                        code="NAV_MAP_LOAD_FAILED",
                        severity="error",
                        stage="nav",
                        message=f"Server did not finish loading map `{map_name}` within 25s.",
                        next_action="Confirm the .bsp is installed on the dedicated server and check server logs.",
                    )
                )
                return res

        backup = _backup_existing_nav(nav_path)
        res.state = "generating"
        res.state_history.append("generating")

        with RCONClient(host=rcon_host, port=rcon_port, password=rcon_password, timeout=10.0) as client:
            client.execute("sv_cheats 1")
            client.execute("tf_bot_quota 0")
            client.execute("tf_bot_kick all")
            client.execute("bot_kick all")
            if incremental:
                client.execute("nav_generate_incremental")
                client.execute("nav_analyze")
                client.execute("nav_save")
            else:
                client.execute("nav_generate")

        info, err_msg = _wait_for_valid_nav_file(
            nav_path,
            timeout=timeout,
            observed_phases=res.observed_phases,
            require_analyzed=not incremental,
        )
        if err_msg is not None or info is None:
            res.state = "failed" if err_msg is not None else "timeout"
            res.state_history.append(res.state)
            res.elapsed_seconds = time.monotonic() - t0
            res.diagnostics.append(
                Diagnostic(
                    code="NAV_GENERATE_FAILED" if err_msg else "NAV_GENERATE_TIMEOUT",
                    severity="error",
                    stage="nav",
                    message=err_msg
                    or f"Timed out after {timeout:.0f}s waiting for {nav_path} to be generated via RCON.",
                    next_action="Ensure the map has valid spawn points (info_player_teamspawn) and solid floor geometry.",
                )
            )
            return res

        succeeded = True
        return _finalize_verified_nav(
            res, info=info, bsp_path=bsp_path, nav_path=nav_path, copy_to=copy_to, t0=t0
        )
    except RCONError as exc:
        res.state = "failed"
        res.state_history.append("failed")
        res.elapsed_seconds = time.monotonic() - t0
        res.diagnostics.append(
            Diagnostic(
                code="RCON_NAV_ERROR",
                severity="error",
                stage="nav",
                message=str(exc),
                next_action="Verify the server is running with RCON enabled and reachable.",
            )
        )
        return res
    finally:
        _restore_or_cleanup_backup(nav_path, backup, succeeded=succeeded)


def _generate_via_hijack(
    *,
    install: TF2Install,
    res: NavGenerateResult,
    map_name: str,
    bsp_path: Path,
    nav_path: Path,
    incremental: bool,
    launch: bool,
    reload_map: bool,
    timeout: float,
    launch_timeout: float,
    copy_to: Path | None,
    t0: float,
) -> NavGenerateResult:
    running = is_tf2_running()
    if not running:
        if not launch:
            res.state = "failed"
            res.state_history.append("failed")
            res.elapsed_seconds = time.monotonic() - t0
            res.diagnostics.append(
                Diagnostic(
                    code="TF2_NOT_RUNNING",
                    severity="error",
                    stage="nav",
                    message="Team Fortress 2 is not currently running.",
                    next_action=(
                        f"Re-run with `--launch` (`tf2-forge maps nav {map_name} --launch`), "
                        f"or launch TF2 first with `tf2-forge play {map_name}`."
                    ),
                )
            )
            return res

        res.state = "launching"
        res.state_history.append("launching")
        launch_res = launch_or_reload_map(install, map_name, bots=0, cheats=True)
        if not launch_res.ok:
            res.state = "failed"
            res.state_history.append("failed")
            res.diagnostics.extend(launch_res.diagnostics)
            res.elapsed_seconds = time.monotonic() - t0
            return res

        # Wait until TF2 starts and responds to a `-hijack` echo probe.
        ready = False
        launch_deadline = time.monotonic() + max(10.0, launch_timeout)
        while time.monotonic() < launch_deadline:
            if is_tf2_running() and _probe_hijack_ready(install, timeout=2.5):
                ready = True
                break
            time.sleep(1.0)
        if not ready:
            res.state = "timeout"
            res.state_history.append("timeout")
            res.elapsed_seconds = time.monotonic() - t0
            res.diagnostics.append(
                Diagnostic(
                    code="TF2_LAUNCH_TIMEOUT",
                    severity="error",
                    stage="nav",
                    message=f"TF2 did not become responsive within {launch_timeout:.0f}s after launch.",
                    next_action="Wait for TF2 to finish loading into the map, then re-run `tf2-forge maps nav`.",
                )
            )
            return res
        # We just freshly launched into `map_name`, no need to reload it again.
        reload_map = False

    log_path = install.tf_dir / "console.log"
    cfgs: list[Path] = []
    backup: Path | None = None
    succeeded = False

    with tf2_hijack_lock(timeout=max(30.0, timeout + 30.0)):
        try:
            if reload_map:
                res.state = "loading_map"
                res.state_history.append("loading_map")
                cfgs.append(_send_hijack_cfg(install, ["tf_bot_quota 0", "sv_cheats 1", "sv_lan 1", f"map {map_name}"]))
                # Wait for the map load to finish by probing with an echo marker.
                time.sleep(1.2)
                load_deadline = time.monotonic() + 30.0
                while time.monotonic() < load_deadline:
                    if _probe_hijack_ready(install, timeout=2.0):
                        break
                    time.sleep(0.5)

            backup = _backup_existing_nav(nav_path)
            reader = _ConsoleLogReader(log_path) if log_path.is_file() else None

            res.state = "generating"
            res.state_history.append("generating")
            if incremental:
                gen_cmds = [
                    "sv_cheats 1",
                    "tf_bot_quota 0",
                    "tf_bot_kick all",
                    "bot_kick all",
                    "nav_generate_incremental",
                    "nav_analyze",
                    "nav_save",
                ]
            else:
                gen_cmds = [
                    "sv_cheats 1",
                    "tf_bot_quota 0",
                    "tf_bot_kick all",
                    "bot_kick all",
                    "nav_generate",
                ]
            cfgs.append(_send_hijack_cfg(install, gen_cmds))

            info, err_msg = _wait_for_valid_nav_file(
                nav_path,
                timeout=timeout,
                reader=reader,
                observed_phases=res.observed_phases,
                require_analyzed=not incremental,
            )
            if err_msg is not None or info is None:
                res.state = "failed" if err_msg is not None else "timeout"
                res.state_history.append(res.state)
                res.elapsed_seconds = time.monotonic() - t0
                res.diagnostics.append(
                    Diagnostic(
                        code="NAV_GENERATE_FAILED" if err_msg else "NAV_GENERATE_TIMEOUT",
                        severity="error",
                        stage="nav",
                        message=err_msg
                        or f"Timed out after {timeout:.0f}s waiting for TF2 to write {nav_path}.",
                        next_action=(
                            "Check `tf/console.log` for nav_generate warnings and ensure the map has "
                            "valid `info_player_teamspawn` entities above walkable brushes."
                        ),
                    )
                )
                return res

            # Brief settle for TF2's automatic post-nav_generate map reload.
            time.sleep(1.0)
            succeeded = True
            return _finalize_verified_nav(
                res, info=info, bsp_path=bsp_path, nav_path=nav_path, copy_to=copy_to, t0=t0
            )
        finally:
            _restore_or_cleanup_backup(nav_path, backup, succeeded=succeeded)
            for c in cfgs:
                _safe_unlink(c)
