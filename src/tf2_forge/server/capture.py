"""In-engine TF2 camera control, screenshot capture, and scripted flythrough video.

Uses official Source Engine commands (`-hijack`, `jpeg`, `getpos`, `setpos`, `setang`,
`jointeam spectator`, `spec_mode 6`, `gameui_hide`) and encodes stepped flythroughs
with `ffmpeg`. Serializes access with map reloads via a shared lock file.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from tf2_forge.bsp import BSPPayloadInfo, extract_bsp_payload_info
from tf2_forge.config import TF2Install
from tf2_forge.maps.validate import Diagnostic
from tf2_forge.maps.vmf import Vec3, _fmt_num
from tf2_forge.server.launcher import is_tf2_running, launch_or_reload_map, tf2_executable

_GETPOS_RE = re.compile(
    r"setpos\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*;"
    r"\s*setang\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)"
)
_FORGE_ORG_RE = re.compile(
    r"FORGE_ORG\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)"
)
_CVAR_RE_TEMPLATE = r'"{name}"\s*=\s*"([^"]*)"'

MAX_VIDEO_FRAMES = 240
MAX_STARTMOVIE_FRAMES = 1800  # 30s @ 60fps safety cap
DEFAULT_TF2_WINDOW_TITLE = "Team Fortress 2 - Direct3D 9 - 64 Bit"


def _resolve_tf2_window_title(requested: str) -> str:
    """Resolve the live TF2 Win32 window title (handles both 'Team Fortress 2' and renderer-suffixed titles)."""
    if sys.platform != "win32":
        return requested
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        titles: list[str] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    titles.append(buf.value)
            return True

        user32.EnumWindows(_enum_cb, 0)
        if requested in titles:
            return requested
        for t in titles:
            if t == "Team Fortress 2" or t.startswith("Team Fortress 2 - "):
                return t
    except Exception:
        pass
    return requested


@dataclass(frozen=True, slots=True)
class CameraPose:
    """Camera/player pose in Hammer units and Source Euler angles (pitch, yaw, roll)."""

    pos: Vec3
    angles: Vec3
    source: str = "requested"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": [round(self.pos[0], 3), round(self.pos[1], 3), round(self.pos[2], 3)],
            "angles": [round(self.angles[0], 3), round(self.angles[1], 3), round(self.angles[2], 3)],
            "source": self.source,
        }


@dataclass(slots=True)
class CaptureResult:
    """Structured result for `capture current` and `capture shot`."""

    ok: bool
    mode: str  # "current" | "shot"
    image_path: Path | None
    requested_pose: CameraPose | None = None
    observed_pose: CameraPose | None = None
    metadata_status: str = "unavailable"  # "ok" | "unavailable" | "console_log_missing"
    restoration_status: str = "not_needed"  # "not_needed" | "restored" | "failed" | "skipped_unverified"
    side_effects: list[str] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "image_path": str(self.image_path) if self.image_path else None,
            "requested_pose": self.requested_pose.to_dict() if self.requested_pose else None,
            "observed_pose": self.observed_pose.to_dict() if self.observed_pose else None,
            "metadata_status": self.metadata_status,
            "restoration_status": self.restoration_status,
            "side_effects": list(self.side_effects),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


@dataclass(slots=True)
class VideoCaptureResult:
    """Structured result for stepped, real-time, or in-engine startmovie video capture."""

    ok: bool
    video_path: Path | None
    frame_count: int
    output_fps: int
    duration_seconds: float
    mode: str = "stepped"  # "stepped" | "realtime" | "startmovie"
    requested_pose: CameraPose | None = None
    restoration_status: str = "not_needed"
    retained_frames_dir: Path | None = None
    side_effects: list[str] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    note: str = "Stepped scripted camera flythrough (output duration = frame_count / output_fps, not real-time recording)."

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "video_path": str(self.video_path) if self.video_path else None,
            "frame_count": self.frame_count,
            "output_fps": self.output_fps,
            "duration_seconds": round(self.duration_seconds, 3),
            "requested_pose": self.requested_pose.to_dict() if self.requested_pose else None,
            "restoration_status": self.restoration_status,
            "retained_frames_dir": str(self.retained_frames_dir) if self.retained_frames_dir else None,
            "side_effects": list(self.side_effects),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "note": self.note,
        }


@contextlib.contextmanager
def tf2_hijack_lock(*, timeout: float = 15.0) -> Iterator[None]:
    """Cross-process lock serializing `-hijack` commands, captures, and map reloads."""
    lock_path = Path(tempfile.gettempdir()) / "tf2_forge_hijack.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = lock_path.open("a+b")
    acquired = False
    deadline = time.monotonic() + max(0.5, timeout)
    try:
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out after {timeout:.1f}s waiting for another tf2-forge capture/reload operation."
                    )
                time.sleep(0.1)
        yield
    finally:
        if acquired:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        f.close()


def _validate_finite_vec3(v: Vec3, label: str) -> Vec3:
    if len(v) != 3 or not all(math.isfinite(c) for c in v):
        raise ValueError(f"{label} must contain 3 finite numbers, got {v!r}.")
    return (float(v[0]), float(v[1]), float(v[2]))


def compute_look_at_angles(pos: Vec3, target: Vec3) -> Vec3:
    """Compute Source Engine `(pitch, yaw, roll=0)` aiming from `pos` toward `target`."""
    px, py, pz = _validate_finite_vec3(pos, "pos")
    tx, ty, tz = _validate_finite_vec3(target, "look_at")
    dx, dy, dz = tx - px, ty - py, tz - pz
    horiz = math.hypot(dx, dy)
    if horiz < 1e-6 and abs(dz) < 1e-6:
        raise ValueError("pos and look_at must not be coincident.")
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = -math.degrees(math.atan2(dz, horiz))
    return (round(pitch, 3), round(yaw, 3), 0.0)


def linear_flythrough_waypoints(
    start_pos: Vec3,
    end_pos: Vec3,
    look_at: Vec3,
    frames: int,
) -> list[CameraPose]:
    """Generate `frames` evenly spaced camera poses moving linearly while tracking `look_at`."""
    if frames < 2 or frames > MAX_VIDEO_FRAMES:
        raise ValueError(f"frames must be between 2 and {MAX_VIDEO_FRAMES}, got {frames}.")
    s = _validate_finite_vec3(start_pos, "from_pos")
    e = _validate_finite_vec3(end_pos, "to_pos")
    target = _validate_finite_vec3(look_at, "look_at")
    poses: list[CameraPose] = []
    for i in range(frames):
        t = i / (frames - 1)
        pos = (s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t, s[2] + (e[2] - s[2]) * t)
        angles = compute_look_at_angles(pos, target)
        poses.append(CameraPose(pos=pos, angles=angles, source="requested"))
    return poses


def orbit_waypoints(
    center: Vec3,
    *,
    radius: float,
    height: float,
    frames: int,
    start_deg: float = 0.0,
    sweep_deg: float = 360.0,
) -> list[CameraPose]:
    """Generate `frames` camera poses orbiting `center` at `radius` and world `height`."""
    if frames < 2 or frames > MAX_VIDEO_FRAMES:
        raise ValueError(f"frames must be between 2 and {MAX_VIDEO_FRAMES}, got {frames}.")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"radius must be a positive finite number, got {radius!r}.")
    if not math.isfinite(height):
        raise ValueError(f"height must be finite, got {height!r}.")
    if not math.isfinite(start_deg) or not math.isfinite(sweep_deg):
        raise ValueError(f"start_deg and sweep_deg must be finite, got {start_deg!r}, {sweep_deg!r}.")
    cx, cy, cz = _validate_finite_vec3(center, "orbit_center")
    poses: list[CameraPose] = []
    # Avoid repeating start frame on a full 360 loop
    denom = frames if abs(sweep_deg % 360.0) < 1e-6 else (frames - 1)
    for i in range(frames):
        deg = start_deg + sweep_deg * (i / denom)
        rad = math.radians(deg)
        pos = (cx + radius * math.cos(rad), cy + radius * math.sin(rad), height)
        angles = compute_look_at_angles(pos, (cx, cy, cz))
        poses.append(CameraPose(pos=pos, angles=angles, source="requested"))
    return poses


def path_flythrough_waypoints(
    path_points: list[Vec3],
    *,
    frames: int = 60,
    offset_z: float = 160.0,
    look_ahead: float = 280.0,
    look_offset_z: float = 64.0,
) -> list[CameraPose]:
    """Resample a multi-point track polyline into smooth evenly-spaced flythrough camera poses."""
    if len(path_points) < 2:
        raise ValueError("path_flythrough_waypoints requires at least 2 points.")
    if frames < 2 or frames > MAX_VIDEO_FRAMES:
        raise ValueError(f"frames must be between 2 and {MAX_VIDEO_FRAMES}, got {frames}.")

    clean = [_validate_finite_vec3(p, f"path_points[{i}]") for i, p in enumerate(path_points)]
    cum = _polyline_cum_lengths(clean)
    total_len = cum[-1]
    if total_len < 1e-3:
        raise ValueError("path_points total length must be > 0.")

    poses: list[CameraPose] = []
    # End camera slightly before the final point so it still looks cleanly onto the finale
    usable_len = max(total_len * 0.94, total_len - 180.0)
    for i in range(frames):
        d = usable_len * (i / (frames - 1))
        base = _sample_polyline(clean, cum, d)
        ahead = _sample_polyline(clean, cum, min(total_len, d + look_ahead))
        cam_pos = (base[0], base[1], base[2] + offset_z)
        target = (ahead[0], ahead[1], ahead[2] + look_offset_z)
        if math.hypot(target[0] - cam_pos[0], target[1] - cam_pos[1]) < 1.0 and abs(target[2] - cam_pos[2]) < 1.0:
            target = (clean[-1][0], clean[-1][1], clean[-1][2] + look_offset_z)
        angles = compute_look_at_angles(cam_pos, target)
        poses.append(CameraPose(pos=cam_pos, angles=angles, source="requested"))
    return poses


def extract_map_track_points(map_script: str | Path) -> list[Vec3]:
    """Extract ordered `path_track` coordinates from a Python map script (`def build() -> VMFMap`)."""
    from tf2_forge.maps.builder import load_map_script

    vmf = load_map_script(map_script)
    nodes: dict[str, tuple[Vec3, str]] = {}
    targets_pointed_to: set[str] = set()
    for ent in vmf.entities:
        if ent.classname != "path_track":
            continue
        tname = ent.properties.get("targetname", "")
        origin_str = ent.properties.get("origin", "")
        nxt = ent.properties.get("target", "")
        parts = origin_str.split()
        if not tname or len(parts) != 3:
            continue
        pos = (float(parts[0]), float(parts[1]), float(parts[2]))
        nodes[tname] = (pos, nxt)
        if nxt:
            targets_pointed_to.add(nxt)

    if not nodes:
        raise ValueError(f"No path_track entities found in {map_script}.")

    starts = [name for name in nodes if name not in targets_pointed_to]
    cur = starts[0] if starts else next(iter(nodes))
    ordered: list[Vec3] = []
    visited: set[str] = set()
    while cur and cur in nodes and cur not in visited:
        visited.add(cur)
        pos, nxt = nodes[cur]
        ordered.append(pos)
        cur = nxt
    return ordered


def _is_complete_jpeg(path: Path) -> bool:
    """Verify file exists, is non-empty, starts with JPEG SOI (FFD8) and ends with EOI (FFD9)."""
    try:
        size = path.stat().st_size
        if size < 4:
            return False
        with path.open("rb") as f:
            head = f.read(2)
            f.seek(-2, os.SEEK_END)
            tail = f.read(2)
        return head == b"\xff\xd8" and tail == b"\xff\xd9"
    except OSError:
        return False


def _wait_for_complete_jpeg(path: Path, *, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    prev_size = -1
    while time.monotonic() < deadline:
        if _is_complete_jpeg(path):
            try:
                cur_size = path.stat().st_size
            except OSError:
                cur_size = -1
            if cur_size > 0 and cur_size == prev_size:
                return True
            prev_size = cur_size
        time.sleep(0.08)
    return _is_complete_jpeg(path)


def _atomic_copy(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.forge_tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)
        return dest
    except OSError:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _send_hijack_cfg(install: TF2Install, commands: list[str]) -> Path:
    """Write a uniquely named temporary `.cfg` in `tf/cfg/` and trigger it via `-hijack +exec`."""
    exe = tf2_executable(install)
    cfg_dir = install.tf_dir / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    cfg_name = f"tf2_forge_cap_{token}.cfg"
    cfg_path = cfg_dir / cfg_name
    cfg_path.write_text("\n".join(commands) + "\n", encoding="utf-8")
    try:
        subprocess.run(
            [str(exe), "-game", "tf", "-hijack", "+exec", cfg_name],
            check=False,
            capture_output=True,
            timeout=20,
        )
    except Exception:
        _safe_unlink(cfg_path)
        raise
    return cfg_path


def _safe_unlink(path: Path | None) -> None:
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


class _ConsoleLogReader:
    """Incremental reader over `tf/console.log` resilient to truncation & partial lines."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        try:
            self.offset = log_path.stat().st_size if log_path.is_file() else 0
        except OSError:
            self.offset = 0
        self._buf = ""

    def read_new_lines(self) -> list[str]:
        """Read any newly appended complete lines from `log_path`."""
        lines: list[str] = []
        if self.log_path.is_file():
            try:
                size = self.log_path.stat().st_size
                if size < self.offset:
                    self.offset = 0
                    self._buf = ""
                if size > self.offset:
                    with self.log_path.open("rb") as f:
                        f.seek(self.offset)
                        chunk = f.read(size - self.offset)
                    self.offset += len(chunk)
                    self._buf += chunk.decode("utf-8", errors="replace")
                    if "\n" in self._buf:
                        parts = self._buf.split("\n")
                        self._buf = parts[-1]
                        lines.extend(p.rstrip("\r") for p in parts[:-1])
            except OSError:
                pass
        return lines

    def poll_region(self, begin_marker: str, end_marker: str, *, timeout: float = 3.0) -> list[str] | None:
        """Wait until both `begin_marker` and `end_marker` appear, returning lines strictly between them."""
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while time.monotonic() < deadline:
            lines.extend(self.read_new_lines())
            region = extract_marker_region(lines, begin_marker, end_marker)
            if region is not None:
                return region
            time.sleep(0.06)

        # Final read + check including any trailing buffered line without newline
        lines.extend(self.read_new_lines())
        final_lines = lines + ([self._buf.rstrip("\r")] if self._buf else [])
        return extract_marker_region(final_lines, begin_marker, end_marker)


def extract_marker_region(lines: list[str], begin_marker: str, end_marker: str) -> list[str] | None:
    """Return lines strictly between exact `begin_marker` and `end_marker` lines, or None."""
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped == begin_marker:
            start_idx = idx + 1
        elif start_idx is not None and stripped == end_marker:
            return lines[start_idx:idx]
    return None


def parse_getpos_lines(lines: list[str]) -> CameraPose | None:
    """Parse `setpos x y z;setang p y r` from TF2 `getpos` console output."""
    for line in lines:
        m = _GETPOS_RE.search(line)
        if m:
            pos = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            ang = (float(m.group(4)), float(m.group(5)), float(m.group(6)))
            return CameraPose(pos=pos, angles=ang, source="getpos")
    return None


def parse_cvar_value(lines: list[str], cvar_name: str) -> str | None:
    """Parse `"<cvar_name>" = "<value>"` from TF2 console output."""
    pat = re.compile(_CVAR_RE_TEMPLATE.format(name=re.escape(cvar_name)), re.IGNORECASE)
    for line in lines:
        m = pat.search(line)
        if m:
            return m.group(1)
    return None


def _query_cvar(install: TF2Install, cvar_name: str, *, timeout: float = 3.0) -> str | None:
    log_path = install.tf_dir / "console.log"
    if not log_path.is_file():
        return None
    reader = _ConsoleLogReader(log_path)
    tok = uuid.uuid4().hex[:8]
    begin_m = f"FORGE_CVAR_BEGIN_{tok}"
    end_m = f"FORGE_CVAR_END_{tok}"
    cfg: Path | None = None
    try:
        cfg = _send_hijack_cfg(install, [f"echo {begin_m}", cvar_name, f"echo {end_m}"])
        region = reader.poll_region(begin_m, end_m, timeout=timeout)
        return parse_cvar_value(region, cvar_name) if region is not None else None
    except (subprocess.TimeoutExpired, OSError):
        return None
    finally:
        _safe_unlink(cfg)


def _restore_cvar(install: TF2Install, cvar_name: str, original_value: str) -> str:
    """Restore a cvar to its saved original value and verify via console query."""
    cfg: Path | None = None
    try:
        cfg = _send_hijack_cfg(install, [f"{cvar_name} {original_value}"])
        time.sleep(0.2)
        current = _query_cvar(install, cvar_name, timeout=2.5)
        if current == original_value:
            return "restored"
        return "failed"
    except (subprocess.TimeoutExpired, OSError):
        return "failed"
    finally:
        _safe_unlink(cfg)


def _resolve_output_path(out_path: str | Path | None, default_name: str) -> Path:
    if out_path is not None:
        return Path(out_path).resolve()
    return (Path("build") / "captures" / default_name).resolve()


def capture_current(
    install: TF2Install,
    *,
    out_path: str | Path | None = None,
    no_hud: bool = False,
    quality: int = 95,
    timeout: float = 8.0,
) -> CaptureResult:
    """Capture a screenshot of TF2's current view without moving the player or closing menus."""
    if not is_tf2_running():
        return CaptureResult(
            ok=False,
            mode="current",
            image_path=None,
            diagnostics=[
                Diagnostic(
                    code="TF2_NOT_RUNNING",
                    severity="error",
                    stage="capture",
                    message="Team Fortress 2 is not currently running.",
                    next_action="Launch TF2 first with `tf2-forge play <map>`.",
                )
            ],
        )

    quality = max(1, min(100, int(quality)))
    token = uuid.uuid4().hex[:10]
    safe_base = f"tf2_forge_curr_{token}"
    shot_src = install.tf_dir / "screenshots" / f"{safe_base}.jpg"
    dest = _resolve_output_path(out_path, f"current_{token}.jpg")
    log_path = install.tf_dir / "console.log"
    diagnostics: list[Diagnostic] = []
    saved_hud: str | None = None
    hud_changed = False
    cfgs: list[Path] = []
    result = CaptureResult(
        ok=False,
        mode="current",
        image_path=None,
        diagnostics=diagnostics,
    )

    with tf2_hijack_lock():
        try:
            if no_hud:
                saved_hud = _query_cvar(install, "cl_drawhud", timeout=3.0)
                if saved_hud is None:
                    result.restoration_status = "skipped_unverified"
                    diagnostics.append(
                        Diagnostic(
                            code="CVAR_QUERY_FAILED",
                            severity="warning",
                            stage="capture",
                            message="Could not verify current `cl_drawhud` value from console.log; skipping --no-hud to avoid overwriting user settings.",
                            next_action="Ensure TF2 was launched with `-condebug` via `tf2-forge play`.",
                        )
                    )
                else:
                    cfgs.append(_send_hijack_cfg(install, ["sv_cheats 1", "cl_drawhud 0"]))
                    hud_changed = True
                    time.sleep(0.35)

            has_log = log_path.is_file()
            reader = _ConsoleLogReader(log_path) if has_log else None
            begin_m = f"FORGE_CAP_BEGIN_{token}"
            end_m = f"FORGE_CAP_END_{token}"
            cfgs.append(
                _send_hijack_cfg(
                    install,
                    [f"echo {begin_m}", "getpos", f"echo {end_m}", f"jpeg {safe_base} {quality}"],
                )
            )

            if reader is not None:
                region = reader.poll_region(begin_m, end_m, timeout=min(3.5, timeout))
                if region is not None:
                    result.observed_pose = parse_getpos_lines(region)
                    result.metadata_status = "ok" if result.observed_pose is not None else "unavailable"
                else:
                    result.metadata_status = "unavailable"
            else:
                result.metadata_status = "console_log_missing"

            if not _wait_for_complete_jpeg(shot_src, timeout=timeout):
                diagnostics.append(
                    Diagnostic(
                        code="CAPTURE_TIMEOUT",
                        severity="error",
                        stage="capture",
                        message=f"Timed out after {timeout:.1f}s waiting for complete JPEG at {shot_src}.",
                        next_action="Ensure TF2 is loaded into a map (not still starting up) and retry.",
                    )
                )
                return result

            result.image_path = _atomic_copy(shot_src, dest)
            result.ok = True
            return result
        finally:
            if hud_changed and saved_hud is not None:
                result.restoration_status = _restore_cvar(install, "cl_drawhud", saved_hud)
                if result.restoration_status != "restored":
                    diagnostics.append(
                        Diagnostic(
                            code="CVAR_RESTORE_FAILED",
                            severity="warning",
                            stage="restore",
                            message=f"Failed to confirm restoration of `cl_drawhud {saved_hud}`.",
                            next_action=f"Run `cl_drawhud {saved_hud}` in TF2 console if HUD remains hidden.",
                        )
                    )
            _safe_unlink(shot_src)
            for c in cfgs:
                _safe_unlink(c)


def capture_shot(
    install: TF2Install,
    *,
    pos: Vec3,
    look_at: Vec3 | None = None,
    angles: Vec3 | None = None,
    out_path: str | Path | None = None,
    no_hud: bool = True,
    quality: int = 95,
    settle_seconds: float = 0.45,
    timeout: float = 8.0,
) -> CaptureResult:
    """Move camera in spectator free-look to `(pos, angles|look_at)` and capture a JPEG.

    Note: This explicitly switches the local player to spectator (`jointeam spectator`,
    `spec_mode 6`) and hides the Escape menu (`gameui_hide`), leaving the player in spectator.
    """
    req_pos = _validate_finite_vec3(pos, "pos")
    if look_at is not None and angles is not None:
        raise ValueError("Specify either `look_at` or `angles`, not both.")
    if look_at is not None:
        req_angles = compute_look_at_angles(req_pos, look_at)
    elif angles is not None:
        req_angles = _validate_finite_vec3(angles, "angles")
    else:
        req_angles = (0.0, 0.0, 0.0)

    requested_pose = CameraPose(pos=req_pos, angles=req_angles, source="requested")

    if not is_tf2_running():
        return CaptureResult(
            ok=False,
            mode="shot",
            image_path=None,
            requested_pose=requested_pose,
            diagnostics=[
                Diagnostic(
                    code="TF2_NOT_RUNNING",
                    severity="error",
                    stage="capture",
                    message="Team Fortress 2 is not currently running.",
                    next_action="Launch TF2 first with `tf2-forge play <map>`.",
                )
            ],
        )

    quality = max(1, min(100, int(quality)))
    token = uuid.uuid4().hex[:10]
    safe_base = f"tf2_forge_shot_{token}"
    shot_src = install.tf_dir / "screenshots" / f"{safe_base}.jpg"
    dest = _resolve_output_path(out_path, f"shot_{token}.jpg")
    log_path = install.tf_dir / "console.log"
    diagnostics: list[Diagnostic] = []
    side_effects = ["player_moved_to_spectator", "game_menu_hidden"]
    saved_hud: str | None = None
    hud_changed = False
    cfgs: list[Path] = []
    result = CaptureResult(
        ok=False,
        mode="shot",
        image_path=None,
        requested_pose=requested_pose,
        side_effects=side_effects,
        diagnostics=diagnostics,
    )

    with tf2_hijack_lock():
        try:
            if no_hud:
                saved_hud = _query_cvar(install, "cl_drawhud", timeout=3.0)
                if saved_hud is None:
                    result.restoration_status = "skipped_unverified"
                    diagnostics.append(
                        Diagnostic(
                            code="CVAR_QUERY_FAILED",
                            severity="warning",
                            stage="capture",
                            message="Could not read original `cl_drawhud` from console.log; keeping HUD unchanged.",
                        )
                    )

            # Stage 1: Unpause menu & switch to free-look spectator
            stage1 = ["sv_cheats 1", "gameui_hide", "closed_htmlpage", "jointeam spectator", "spec_mode 6"]
            cfgs.append(_send_hijack_cfg(install, stage1))
            time.sleep(max(0.25, settle_seconds))

            # Stage 2: Position camera (+ hide HUD if saved_hud verified)
            stage2 = [
                "gameui_hide",
                "spec_mode 6",
                f"setpos {_fmt_num(req_pos[0])} {_fmt_num(req_pos[1])} {_fmt_num(req_pos[2])}",
                f"setang {_fmt_num(req_angles[0])} {_fmt_num(req_angles[1])} {_fmt_num(req_angles[2])}",
            ]
            if no_hud and saved_hud is not None:
                stage2.append("cl_drawhud 0")
                hud_changed = True
            cfgs.append(_send_hijack_cfg(install, stage2))
            time.sleep(max(0.2, settle_seconds))

            # Stage 3: Capture JPEG + observed getpos metadata
            has_log = log_path.is_file()
            reader = _ConsoleLogReader(log_path) if has_log else None
            begin_m = f"FORGE_SHOT_BEGIN_{token}"
            end_m = f"FORGE_SHOT_END_{token}"
            cfgs.append(
                _send_hijack_cfg(
                    install,
                    [f"echo {begin_m}", "getpos", f"echo {end_m}", f"jpeg {safe_base} {quality}"],
                )
            )

            if reader is not None:
                region = reader.poll_region(begin_m, end_m, timeout=min(3.5, timeout))
                if region is not None:
                    result.observed_pose = parse_getpos_lines(region)
                    result.metadata_status = "ok" if result.observed_pose is not None else "unavailable"
                else:
                    result.metadata_status = "unavailable"
            else:
                result.metadata_status = "console_log_missing"

            if not _wait_for_complete_jpeg(shot_src, timeout=timeout):
                diagnostics.append(
                    Diagnostic(
                        code="CAPTURE_TIMEOUT",
                        severity="error",
                        stage="capture",
                        message=f"Timed out after {timeout:.1f}s waiting for complete JPEG at {shot_src}.",
                        next_action="Ensure TF2 is loaded into a map and retry.",
                    )
                )
                return result

            result.image_path = _atomic_copy(shot_src, dest)
            result.ok = True
            return result
        finally:
            if hud_changed and saved_hud is not None:
                result.restoration_status = _restore_cvar(install, "cl_drawhud", saved_hud)
                if result.restoration_status != "restored":
                    diagnostics.append(
                        Diagnostic(
                            code="CVAR_RESTORE_FAILED",
                            severity="warning",
                            stage="restore",
                            message=f"Failed to confirm restoration of `cl_drawhud {saved_hud}`.",
                            next_action=f"Run `cl_drawhud {saved_hud}` in TF2 console if HUD remains hidden.",
                        )
                    )
            _safe_unlink(shot_src)
            for c in cfgs:
                _safe_unlink(c)


def capture_flythrough_video(
    install: TF2Install,
    *,
    waypoints: list[CameraPose],
    out_path: str | Path | None = None,
    fps: int = 15,
    no_hud: bool = True,
    quality: int = 90,
    settle_seconds: float = 0.16,
    timeout_per_frame: float = 6.0,
) -> VideoCaptureResult:
    """Capture a stepped scripted camera flythrough and encode to `.mp4` with `ffmpeg`."""
    if len(waypoints) < 2 or len(waypoints) > MAX_VIDEO_FRAMES:
        raise ValueError(f"waypoints count must be between 2 and {MAX_VIDEO_FRAMES}, got {len(waypoints)}.")
    if fps < 1 or fps > 60:
        raise ValueError(f"fps must be between 1 and 60, got {fps}.")

    duration = len(waypoints) / float(fps)
    result = VideoCaptureResult(
        ok=False,
        video_path=None,
        frame_count=len(waypoints),
        output_fps=fps,
        duration_seconds=duration,
        side_effects=["player_moved_to_spectator", "game_menu_hidden"],
    )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        result.diagnostics.append(
            Diagnostic(
                code="FFMPEG_MISSING",
                severity="error",
                stage="encode",
                message="`ffmpeg` was not found on PATH; cannot encode flythrough video.",
                next_action="Install ffmpeg and ensure it is available on PATH.",
            )
        )
        return result

    if not is_tf2_running():
        result.diagnostics.append(
            Diagnostic(
                code="TF2_NOT_RUNNING",
                severity="error",
                stage="capture",
                message="Team Fortress 2 is not currently running.",
                next_action="Launch TF2 first with `tf2-forge play <map>`.",
            )
        )
        return result

    quality = max(1, min(100, int(quality)))
    token = uuid.uuid4().hex[:10]
    dest = _resolve_output_path(out_path, f"flythrough_{token}.mp4")
    scratch_dir = (Path("build") / "captures" / f"_video_{token}").resolve()
    saved_hud: str | None = None
    hud_changed = False
    cfgs: list[Path] = []
    tmp_mp4: Path | None = None
    encode_succeeded = False

    with tf2_hijack_lock():
        try:
            scratch_dir.mkdir(parents=True, exist_ok=True)
            if no_hud:
                saved_hud = _query_cvar(install, "cl_drawhud", timeout=3.0)
                if saved_hud is None:
                    result.restoration_status = "skipped_unverified"
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_QUERY_FAILED",
                            severity="warning",
                            stage="capture",
                            message="Could not read original `cl_drawhud` from console.log; keeping HUD unchanged.",
                        )
                    )

            # Enter spectator once
            setup_cmds = ["sv_cheats 1", "gameui_hide", "closed_htmlpage", "jointeam spectator", "spec_mode 6"]
            if no_hud and saved_hud is not None:
                setup_cmds.append("cl_drawhud 0")
                hud_changed = True
            cfgs.append(_send_hijack_cfg(install, setup_cmds))
            time.sleep(0.45)

            for idx, wp in enumerate(waypoints):
                move_cfg = _send_hijack_cfg(
                    install,
                    [
                        "gameui_hide",
                        f"setpos {_fmt_num(wp.pos[0])} {_fmt_num(wp.pos[1])} {_fmt_num(wp.pos[2])}",
                        f"setang {_fmt_num(wp.angles[0])} {_fmt_num(wp.angles[1])} {_fmt_num(wp.angles[2])}",
                    ],
                )
                cfgs.append(move_cfg)
                time.sleep(max(0.08, settle_seconds))

                frame_base = f"tf2_forge_v_{token}_{idx:04d}"
                shot_src = install.tf_dir / "screenshots" / f"{frame_base}.jpg"
                cap_cfg = _send_hijack_cfg(install, [f"jpeg {frame_base} {quality}"])
                cfgs.append(cap_cfg)

                if not _wait_for_complete_jpeg(shot_src, timeout=timeout_per_frame):
                    _safe_unlink(shot_src)
                    if idx > 0:
                        result.retained_frames_dir = scratch_dir
                    result.diagnostics.append(
                        Diagnostic(
                            code="CAPTURE_TIMEOUT",
                            severity="error",
                            stage="capture",
                            message=f"Timed out capturing frame {idx + 1}/{len(waypoints)} ({shot_src}).",
                            next_action=(
                                f"Partial frames retained at {scratch_dir}."
                                if idx > 0
                                else "Ensure TF2 is loaded into a map and retry."
                            ),
                        )
                    )
                    return result

                frame_dst = scratch_dir / f"frame_{idx:04d}.jpg"
                shutil.move(str(shot_src), str(frame_dst))
                _safe_unlink(move_cfg)
                _safe_unlink(cap_cfg)

            # Encode with ffmpeg (universal H.264 yuv420p)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = dest.with_name(f"{dest.stem}.forge_tmp.mp4")
            ff_cmd = [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(scratch_dir / "frame_%04d.jpg"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_mp4),
            ]
            proc = subprocess.run(
                ff_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
                _safe_unlink(tmp_mp4)
                log_file = scratch_dir / "ffmpeg.log"
                log_file.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
                result.retained_frames_dir = scratch_dir
                result.diagnostics.append(
                    Diagnostic(
                        code="ENCODE_FAILED",
                        severity="error",
                        stage="encode",
                        message=f"ffmpeg exited with code {proc.returncode}. Log: {log_file}",
                        next_action=f"Inspect {log_file}; captured frames retained in {scratch_dir}.",
                    )
                )
                return result

            os.replace(tmp_mp4, dest)
            encode_succeeded = True
            result.video_path = dest
            result.ok = True
            return result
        finally:
            if not encode_succeeded:
                _safe_unlink(tmp_mp4)
            if hud_changed and saved_hud is not None:
                result.restoration_status = _restore_cvar(install, "cl_drawhud", saved_hud)
                if result.restoration_status != "restored":
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_RESTORE_FAILED",
                            severity="warning",
                            stage="restore",
                            message=f"Failed to confirm restoration of `cl_drawhud {saved_hud}`.",
                        )
                    )
            for c in cfgs:
                _safe_unlink(c)
            if scratch_dir.exists() and (encode_succeeded or not any(scratch_dir.iterdir())):
                shutil.rmtree(scratch_dir, ignore_errors=True)


def _resolve_optional_pose(
    pos: Vec3 | None,
    look_at: Vec3 | None,
    angles: Vec3 | None,
) -> CameraPose | None:
    if pos is None:
        if look_at is not None or angles is not None:
            raise ValueError("--look-at / --angles require --pos.")
        return None
    req_pos = _validate_finite_vec3(pos, "pos")
    if look_at is not None and angles is not None:
        raise ValueError("Specify either `look_at` or `angles`, not both.")
    if look_at is not None:
        req_angles = compute_look_at_angles(req_pos, look_at)
    elif angles is not None:
        req_angles = _validate_finite_vec3(angles, "angles")
    else:
        req_angles = (0.0, 0.0, 0.0)
    return CameraPose(pos=req_pos, angles=req_angles, source="requested")


def _move_to_spectator_pose(
    install: TF2Install,
    pose: CameraPose,
    cfgs: list[Path],
    *,
    settle_spectator: float = 1.1,
    settle_pose: float = 0.35,
) -> None:
    """Two-stage spectator teleport so deathcam & MOTD/team panels clear before `setpos`."""
    stage1 = [
        "sv_cheats 1",
        "gameui_hide",
        "closed_htmlpage",
        "hidepanel info",
        "hidepanel mapinfo",
        "hidepanel team",
        "hidepanel class",
        "jointeam spectator",
        "spec_mode 6",
    ]
    cfgs.append(_send_hijack_cfg(install, stage1))
    time.sleep(max(0.01, settle_spectator))

    stage2 = [
        "gameui_hide",
        "hidepanel info",
        "hidepanel mapinfo",
        "hidepanel team",
        "hidepanel class",
        "spec_mode 6",
        f"setpos {_fmt_num(pose.pos[0])} {_fmt_num(pose.pos[1])} {_fmt_num(pose.pos[2])}",
        f"setang {_fmt_num(pose.angles[0])} {_fmt_num(pose.angles[1])} {_fmt_num(pose.angles[2])}",
    ]
    cfgs.append(_send_hijack_cfg(install, stage2))
    time.sleep(max(0.01, settle_pose))


def capture_realtime_video(
    install: TF2Install,
    *,
    duration: float = 8.0,
    fps: int = 60,
    pos: Vec3 | None = None,
    look_at: Vec3 | None = None,
    angles: Vec3 | None = None,
    drive_cart: int = 0,
    no_hud: bool = False,
    out_path: str | Path | None = None,
    window_title: str = DEFAULT_TF2_WINDOW_TITLE,
    settle_spectator: float = 1.1,
    settle_pose: float = 0.35,
) -> VideoCaptureResult:
    """Capture a real-time 60 FPS video of the live TF2 window via `ffmpeg gdigrab` (Option B).

    Optionally teleports spectator camera to `pos` (with two-stage deathcam settle) and/or
    drives a Payload map's cart (`drive_cart=1..3` firing `pl_train_case` + `pl_watcher`)
    during the recording, then cleanly stops the cart and restores any changed `cl_drawhud`.
    """
    if not math.isfinite(duration) or duration < 0.5 or duration > 60.0:
        raise ValueError(f"duration must be between 0.5 and 60.0 seconds, got {duration!r}.")
    if fps < 1 or fps > 60:
        raise ValueError(f"fps must be between 1 and 60, got {fps}.")
    if drive_cart < 0 or drive_cart > 3:
        raise ValueError(f"drive_cart must be 0..3, got {drive_cart}.")

    requested_pose = _resolve_optional_pose(pos, look_at, angles)
    side_effects: list[str] = []
    if requested_pose is not None:
        side_effects.extend(["player_moved_to_spectator", "game_menu_hidden"])
    if drive_cart > 0:
        side_effects.append(f"payload_cart_driven_level_{drive_cart}")

    result = VideoCaptureResult(
        ok=False,
        mode="realtime",
        video_path=None,
        frame_count=int(round(duration * fps)),
        output_fps=fps,
        duration_seconds=float(duration),
        requested_pose=requested_pose,
        side_effects=side_effects,
        note=(
            "Real-time visible-window capture via ffmpeg gdigrab "
            "(requires the TF2 window to be visible and unminimized)."
        ),
    )

    if sys.platform != "win32":
        result.diagnostics.append(
            Diagnostic(
                code="UNSUPPORTED_PLATFORM",
                severity="error",
                stage="capture",
                message="Real-time `gdigrab` window capture is only supported on Windows.",
                next_action="Use `--mode startmovie` or `--mode stepped` instead.",
            )
        )
        return result

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        result.diagnostics.append(
            Diagnostic(
                code="FFMPEG_MISSING",
                severity="error",
                stage="encode",
                message="`ffmpeg` was not found on PATH; cannot record real-time video.",
                next_action="Install ffmpeg and ensure it is available on PATH.",
            )
        )
        return result

    if not is_tf2_running():
        result.diagnostics.append(
            Diagnostic(
                code="TF2_NOT_RUNNING",
                severity="error",
                stage="capture",
                message="Team Fortress 2 is not currently running.",
                next_action="Launch TF2 first with `tf2-forge play <map>`.",
            )
        )
        return result

    token = uuid.uuid4().hex[:10]
    dest = _resolve_output_path(out_path, f"realtime_{token}.mp4")
    saved_hud: str | None = None
    saved_focus_sleep: str | None = None
    hud_changed = False
    focus_sleep_changed = False
    cart_started = False
    cfgs: list[Path] = []
    tmp_mp4: Path | None = None

    with tf2_hijack_lock():
        try:
            saved_focus_sleep = _query_cvar(install, "engine_no_focus_sleep", timeout=2.0)

            if no_hud:
                saved_hud = _query_cvar(install, "cl_drawhud", timeout=3.0)
                if saved_hud is None:
                    result.restoration_status = "skipped_unverified"
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_QUERY_FAILED",
                            severity="warning",
                            stage="capture",
                            message="Could not read original `cl_drawhud` from console.log; keeping HUD unchanged.",
                        )
                    )

            if requested_pose is not None:
                _move_to_spectator_pose(
                    install,
                    requested_pose,
                    cfgs,
                    settle_spectator=settle_spectator,
                    settle_pose=settle_pose,
                )

            pre_cmds: list[str] = []
            if saved_focus_sleep is not None and saved_focus_sleep != "0":
                pre_cmds.append("engine_no_focus_sleep 0")
                focus_sleep_changed = True
            if no_hud and saved_hud is not None:
                pre_cmds.extend(["sv_cheats 1", "cl_drawhud 0"])
                hud_changed = True
            if drive_cart > 0:
                pre_cmds.extend(
                    [
                        "sv_cheats 1",
                        "gameui_hide",
                        f"ent_fire pl_watcher SetNumTrainCappers {drive_cart}",
                        f"ent_fire pl_train_case InValue {drive_cart}",
                    ]
                )
                cart_started = True
            if pre_cmds:
                cfgs.append(_send_hijack_cfg(install, pre_cmds))
                time.sleep(0.15)

            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = dest.with_name(f"{dest.stem}.forge_tmp.mp4")
            resolved_title = _resolve_tf2_window_title(window_title)
            ff_cmd = [
                ffmpeg,
                "-y",
                "-f",
                "gdigrab",
                "-framerate",
                str(fps),
                "-t",
                f"{duration:.3f}",
                "-i",
                f"title={resolved_title}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_mp4),
            ]
            proc = subprocess.run(
                ff_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(30.0, duration + 30.0),
                check=False,
            )
            if proc.returncode != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
                _safe_unlink(tmp_mp4)
                err_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
                result.diagnostics.append(
                    Diagnostic(
                        code="REALTIME_CAPTURE_FAILED",
                        severity="error",
                        stage="capture",
                        message=f"ffmpeg gdigrab exited with code {proc.returncode}: {err_tail}",
                        next_action=(
                            "Ensure TF2 is running in a visible unminimized window, or use `--mode startmovie`."
                        ),
                    )
                )
                return result

            os.replace(tmp_mp4, dest)
            result.video_path = dest
            result.ok = True
            return result
        finally:
            if not result.ok:
                _safe_unlink(tmp_mp4)
            if cart_started:
                try:
                    cfgs.append(
                        _send_hijack_cfg(
                            install,
                            [
                                "ent_fire pl_train_case InValue 0",
                                "ent_fire pl_watcher SetNumTrainCappers 0",
                            ],
                        )
                    )
                except (subprocess.TimeoutExpired, OSError):
                    pass
            if focus_sleep_changed and saved_focus_sleep is not None:
                _restore_cvar(install, "engine_no_focus_sleep", saved_focus_sleep)
            if hud_changed and saved_hud is not None:
                result.restoration_status = _restore_cvar(install, "cl_drawhud", saved_hud)
                if result.restoration_status != "restored":
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_RESTORE_FAILED",
                            severity="warning",
                            stage="restore",
                            message=f"Failed to confirm restoration of `cl_drawhud {saved_hud}`.",
                        )
                    )
            for c in cfgs:
                _safe_unlink(c)


def capture_startmovie_video(
    install: TF2Install,
    *,
    duration: float = 5.0,
    fps: int = 60,
    pos: Vec3 | None = None,
    look_at: Vec3 | None = None,
    angles: Vec3 | None = None,
    drive_cart: int = 0,
    no_hud: bool = False,
    out_path: str | Path | None = None,
    wall_timeout: float | None = None,
    settle_spectator: float = 1.1,
    settle_pose: float = 0.35,
) -> VideoCaptureResult:
    """Capture a deterministic in-engine 60 FPS video via Source `host_framerate` + `startmovie jpg` (Option A).

    Locks Source simulation to exact `1/fps` steps so zero frames are dropped even if the
    TF2 window is unfocused or occluded, then restores `endmovie` and `host_framerate 0`
    in `finally:` and encodes the JPEG sequence into `.mp4` via `ffmpeg`.
    """
    if not math.isfinite(duration) or duration < 0.5 or duration > 30.0:
        raise ValueError(f"duration must be between 0.5 and 30.0 seconds, got {duration!r}.")
    if fps < 1 or fps > 60:
        raise ValueError(f"fps must be between 1 and 60, got {fps}.")
    if drive_cart < 0 or drive_cart > 3:
        raise ValueError(f"drive_cart must be 0..3, got {drive_cart}.")

    target_frames = max(2, int(round(duration * fps)))
    if target_frames > MAX_STARTMOVIE_FRAMES:
        raise ValueError(
            f"Requested {target_frames} frames exceeds MAX_STARTMOVIE_FRAMES ({MAX_STARTMOVIE_FRAMES})."
        )

    requested_pose = _resolve_optional_pose(pos, look_at, angles)
    side_effects = ["host_framerate_locked_during_capture"]
    if requested_pose is not None:
        side_effects.extend(["player_moved_to_spectator", "game_menu_hidden"])
    if drive_cart > 0:
        side_effects.append(f"payload_cart_driven_level_{drive_cart}")

    result = VideoCaptureResult(
        ok=False,
        mode="startmovie",
        video_path=None,
        frame_count=0,
        output_fps=fps,
        duration_seconds=0.0,
        requested_pose=requested_pose,
        side_effects=side_effects,
        note=(
            f"Deterministic in-engine Source startmovie capture (host_framerate {fps} + "
            "startmovie jpg, zero dropped frames, works even if window is obscured)."
        ),
    )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        result.diagnostics.append(
            Diagnostic(
                code="FFMPEG_MISSING",
                severity="error",
                stage="encode",
                message="`ffmpeg` was not found on PATH; cannot encode startmovie video.",
                next_action="Install ffmpeg and ensure it is available on PATH.",
            )
        )
        return result

    if not is_tf2_running():
        result.diagnostics.append(
            Diagnostic(
                code="TF2_NOT_RUNNING",
                severity="error",
                stage="capture",
                message="Team Fortress 2 is not currently running.",
                next_action="Launch TF2 first with `tf2-forge play <map>`.",
            )
        )
        return result

    token = uuid.uuid4().hex[:10]
    prefix = f"tf2_forge_sm_{token}_"
    dest = _resolve_output_path(out_path, f"startmovie_{token}.mp4")
    scratch_dir = (Path("build") / "captures" / f"_sm_{token}").resolve()
    saved_hud: str | None = None
    saved_framerate: str = "0"
    hud_changed = False
    recording_started = False
    recording_stopped = False
    cart_started = False
    encode_succeeded = False
    tmp_mp4: Path | None = None
    cfgs: list[Path] = []
    effective_timeout = wall_timeout if wall_timeout is not None else max(30.0, target_frames * 0.25)

    def _stop_movie_and_cart() -> None:
        nonlocal recording_stopped
        if recording_stopped:
            return
        stop_cmds = ["endmovie", f"host_framerate {saved_framerate}"]
        if cart_started:
            stop_cmds.extend(
                [
                    "ent_fire pl_train_case InValue 0",
                    "ent_fire pl_watcher SetNumTrainCappers 0",
                ]
            )
        cfgs.append(_send_hijack_cfg(install, stop_cmds))
        recording_stopped = True

    with tf2_hijack_lock():
        try:
            scratch_dir.mkdir(parents=True, exist_ok=True)
            queried_fr = _query_cvar(install, "host_framerate", timeout=2.5)
            if queried_fr is not None:
                saved_framerate = queried_fr

            if no_hud:
                saved_hud = _query_cvar(install, "cl_drawhud", timeout=3.0)
                if saved_hud is None:
                    result.restoration_status = "skipped_unverified"
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_QUERY_FAILED",
                            severity="warning",
                            stage="capture",
                            message="Could not read original `cl_drawhud` from console.log; keeping HUD unchanged.",
                        )
                    )

            if requested_pose is not None:
                _move_to_spectator_pose(
                    install,
                    requested_pose,
                    cfgs,
                    settle_spectator=settle_spectator,
                    settle_pose=settle_pose,
                )

            start_cmds = ["sv_cheats 1", "gameui_hide"]
            if no_hud and saved_hud is not None:
                start_cmds.append("cl_drawhud 0")
                hud_changed = True
            if drive_cart > 0:
                start_cmds.extend(
                    [
                        f"ent_fire pl_watcher SetNumTrainCappers {drive_cart}",
                        f"ent_fire pl_train_case InValue {drive_cart}",
                    ]
                )
                cart_started = True
            start_cmds.extend([f"host_framerate {fps}", f"startmovie {prefix} jpg"])

            cfgs.append(_send_hijack_cfg(install, start_cmds))
            recording_started = True

            # Poll tf/ until target_frames JPEGs have been written (or wall_timeout expires)
            deadline = time.monotonic() + effective_timeout
            while time.monotonic() < deadline:
                found = list(install.tf_dir.glob(f"{prefix}*.jpg"))
                if len(found) >= target_frames:
                    break
                time.sleep(0.1)

            _stop_movie_and_cart()
            time.sleep(0.35)

            raw_frames = sorted(install.tf_dir.glob(f"{prefix}*.jpg"))
            if len(raw_frames) < 2:
                result.diagnostics.append(
                    Diagnostic(
                        code="STARTMOVIE_NO_FRAMES",
                        severity="error",
                        stage="capture",
                        message=(
                            f"TF2 produced only {len(raw_frames)} startmovie frame(s) in {install.tf_dir} "
                            f"(expected {target_frames})."
                        ),
                        next_action="Ensure TF2 is loaded into a map (not paused in main menu) and retry.",
                    )
                )
                return result

            selected = raw_frames[:target_frames]
            # Wait briefly for the final selected frame to finish flushing to disk
            _wait_for_complete_jpeg(selected[-1], timeout=3.0)

            valid_count = 0
            for src_frame in selected:
                if _is_complete_jpeg(src_frame):
                    shutil.move(str(src_frame), str(scratch_dir / f"frame_{valid_count:04d}.jpg"))
                    valid_count += 1
                else:
                    _safe_unlink(src_frame)

            # Remove any extra tail frames past target_frames and any wav files owned by this token
            for extra in install.tf_dir.glob(f"{prefix}*"):
                _safe_unlink(extra)

            if valid_count < 2:
                if valid_count > 0:
                    result.retained_frames_dir = scratch_dir
                result.diagnostics.append(
                    Diagnostic(
                        code="STARTMOVIE_INCOMPLETE_FRAMES",
                        severity="error",
                        stage="capture",
                        message=f"Only {valid_count} valid JPEG frame(s) were captured.",
                    )
                )
                return result

            result.frame_count = valid_count
            result.duration_seconds = valid_count / float(fps)

            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = dest.with_name(f"{dest.stem}.forge_tmp.mp4")
            ff_cmd = [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(scratch_dir / "frame_%04d.jpg"),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_mp4),
            ]
            proc = subprocess.run(
                ff_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                check=False,
            )
            if proc.returncode != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
                _safe_unlink(tmp_mp4)
                log_file = scratch_dir / "ffmpeg.log"
                log_file.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
                result.retained_frames_dir = scratch_dir
                result.diagnostics.append(
                    Diagnostic(
                        code="ENCODE_FAILED",
                        severity="error",
                        stage="encode",
                        message=f"ffmpeg exited with code {proc.returncode}. Log: {log_file}",
                        next_action=f"Inspect {log_file}; captured frames retained in {scratch_dir}.",
                    )
                )
                return result

            os.replace(tmp_mp4, dest)
            encode_succeeded = True
            result.video_path = dest
            result.ok = True
            return result
        finally:
            if not encode_succeeded:
                _safe_unlink(tmp_mp4)
            if recording_started and not recording_stopped:
                try:
                    _stop_movie_and_cart()
                except (subprocess.TimeoutExpired, OSError):
                    pass
            if hud_changed and saved_hud is not None:
                result.restoration_status = _restore_cvar(install, "cl_drawhud", saved_hud)
                if result.restoration_status != "restored":
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_RESTORE_FAILED",
                            severity="warning",
                            stage="restore",
                            message=f"Failed to confirm restoration of `cl_drawhud {saved_hud}`.",
                        )
                    )
            for leftover in install.tf_dir.glob(f"{prefix}*"):
                _safe_unlink(leftover)
            for c in cfgs:
                _safe_unlink(c)
            if scratch_dir.exists() and (encode_succeeded or not any(scratch_dir.iterdir())):
                shutil.rmtree(scratch_dir, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class DirectorStation:
    """One track-corridor broadcast camera station for `capture payload-run --camera director`."""

    index: int
    start_dist: float
    end_dist: float
    pose: CameraPose


@dataclass(slots=True)
class PayloadRunResult:
    """Structured result for a full-map Payload capping recording (`chase` or `director`)."""

    ok: bool
    map_name: str
    camera_mode: str  # "chase" | "director"
    video_path: Path | None
    output_fps: int
    timescale: float
    wall_duration_seconds: float
    reached_goal: bool = False
    progress_percent: float = 0.0
    checkpoints_total: int = 0
    checkpoints_reached: list[str] = field(default_factory=list)
    bot_reteleports: int = 0
    camera_cuts: int = 0
    last_cart_pos: Vec3 | None = None
    restoration_status: str = "not_needed"
    diagnostics: list[Diagnostic] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "map_name": self.map_name,
            "camera_mode": self.camera_mode,
            "video_path": str(self.video_path) if self.video_path else None,
            "output_fps": self.output_fps,
            "timescale": self.timescale,
            "wall_duration_seconds": round(self.wall_duration_seconds, 2),
            "reached_goal": self.reached_goal,
            "progress_percent": round(self.progress_percent, 1),
            "checkpoints_total": self.checkpoints_total,
            "checkpoints_reached": list(self.checkpoints_reached),
            "bot_reteleports": self.bot_reteleports,
            "camera_cuts": self.camera_cuts,
            "last_cart_pos": [round(c, 1) for c in self.last_cart_pos] if self.last_cart_pos else None,
            "restoration_status": self.restoration_status,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "note": self.note,
        }


def _polyline_cum_lengths(points: list[Vec3]) -> list[float]:
    cum: list[float] = [0.0]
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        dz = points[i][2] - points[i - 1][2]
        cum.append(cum[-1] + math.sqrt(dx * dx + dy * dy + dz * dz))
    return cum


def _sample_polyline(points: list[Vec3], cum: list[float], dist: float) -> Vec3:
    total = cum[-1]
    d = max(0.0, min(total, dist))
    for i in range(1, len(cum)):
        if d <= cum[i] or i == len(cum) - 1:
            seg = cum[i] - cum[i - 1]
            t = 0.0 if seg < 1e-6 else (d - cum[i - 1]) / seg
            a, b = points[i - 1], points[i]
            return (
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            )
    return points[-1]


def _project_point_onto_polyline(points: list[Vec3], cum: list[float], pos: Vec3) -> tuple[float, float]:
    """Return `(arc_distance, euclidean_dist)` of the closest point on `points` to `pos`."""
    best_dist_sq = float("inf")
    best_arc = 0.0
    px, py, pz = pos
    for i in range(1, len(points)):
        ax, ay, az = points[i - 1]
        bx, by, bz = points[i]
        vx, vy, vz = bx - ax, by - ay, bz - az
        seg_sq = vx * vx + vy * vy + vz * vz
        if seg_sq < 1e-6:
            t = 0.0
        else:
            t = ((px - ax) * vx + (py - ay) * vy + (pz - az) * vz) / seg_sq
            t = max(0.0, min(1.0, t))
        cx, cy, cz = ax + vx * t, ay + vy * t, az + vz * t
        d_sq = (px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2
        if d_sq < best_dist_sq:
            best_dist_sq = d_sq
            best_arc = cum[i - 1] + (cum[i] - cum[i - 1]) * t
    return best_arc, math.sqrt(best_dist_sq)


def plan_director_cameras(
    payload_info: BSPPayloadInfo,
    *,
    cam_height: float = 135.0,
) -> list[DirectorStation]:
    """Build unobstructed track-corridor broadcast camera stations covering CP 1 through Finale.

    Placing each camera directly above the track polyline guarantees it stays inside
    playable air (never clipping into cliffs, buildings, or tunnel walls on Valve or custom maps).
    """
    pts = payload_info.path_points
    cum = _polyline_cum_lengths(pts)
    total = cum[-1]
    if total < 64.0:
        raise ValueError("Payload track is too short to plan director cameras.")

    num_stations = max(4, min(14, int(round(total / 850.0))))
    seg_span = total / num_stations
    stations: list[DirectorStation] = []

    for i in range(num_stations):
        s0 = i * seg_span
        s1 = (i + 1) * seg_span
        if i == num_stations - 1:
            # Finale shot: look forward from ~280 HU behind the goal onto the final cap/explosion
            cam_d = max(0.0, total - 280.0)
            look_d = total
        else:
            # Look back along the corridor onto the oncoming cart from slightly past segment end
            cam_d = min(total, s1 + 120.0)
            look_d = s0 + (s1 - s0) * 0.45

        cam_base = _sample_polyline(pts, cum, cam_d)
        look_base = _sample_polyline(pts, cum, look_d)
        cam_pos: Vec3 = (cam_base[0], cam_base[1], cam_base[2] + cam_height)
        look_target: Vec3 = (look_base[0], look_base[1], look_base[2] + 52.0)
        if math.hypot(look_target[0] - cam_pos[0], look_target[1] - cam_pos[1]) < 16.0:
            look_target = (pts[-1][0], pts[-1][1], pts[-1][2] + 52.0)
        angles = compute_look_at_angles(cam_pos, look_target)
        stations.append(
            DirectorStation(
                index=i,
                start_dist=s0,
                end_dist=s1,
                pose=CameraPose(pos=cam_pos, angles=angles, source="requested"),
            )
        )
    return stations


def _query_entity_origin(install: TF2Install, targetname: str, *, timeout: float = 2.0) -> Vec3 | None:
    """Query an entity's live `(x, y, z)` origin via TF2 VScript (`script printl(...)`)."""
    log_path = install.tf_dir / "console.log"
    if not log_path.is_file():
        return None
    reader = _ConsoleLogReader(log_path)
    tok = uuid.uuid4().hex[:8]
    begin_m = f"FORGE_ORG_BEGIN_{tok}"
    end_m = f"FORGE_ORG_END_{tok}"
    safe_name = targetname.replace('"', "").replace(";", "")
    script_cmd = f'script printl("FORGE_ORG " + Entities.FindByName(null, "{safe_name}").GetOrigin().ToKVString())'
    cfg: Path | None = None
    try:
        cfg = _send_hijack_cfg(install, [f"echo {begin_m}", script_cmd, f"echo {end_m}"])
        region = reader.poll_region(begin_m, end_m, timeout=timeout)
        if region is None:
            return None
        for line in region:
            m = _FORGE_ORG_RE.search(line)
            if m:
                return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        return None
    except subprocess.TimeoutExpired:
        return None
    finally:
        _safe_unlink(cfg)


_FORGE_CAP_CP_RE = re.compile(r"FORGE_CAP_CP\s+([-+]?\d+)")
_FORGE_CAP_GR_RE = re.compile(r"FORGE_CAP_GR\s+([-+]?\d+)\s+([-+]?\d+)")


def _query_payload_goal_captured(
    install: TF2Install,
    final_cp_name: str | None,
    *,
    timeout: float = 1.5,
) -> bool:
    """Verify via live TF2 VScript whether the final Payload CP is BLU-owned or BLU won the round."""
    log_path = install.tf_dir / "console.log"
    if not log_path.is_file():
        return False
    reader = _ConsoleLogReader(log_path)
    tok = uuid.uuid4().hex[:8]
    begin_m = f"FORGE_CAP_BEGIN_{tok}"
    end_m = f"FORGE_CAP_END_{tok}"
    cmds = [f"echo {begin_m}"]
    if final_cp_name:
        safe_cp = final_cp_name.replace('"', "").replace(";", "")
        cmds.append(
            f'script printl("FORGE_CAP_CP " + NetProps.GetPropInt(Entities.FindByName(null, "{safe_cp}"), "m_iTeamNum"))'
        )
    cmds.append(
        'script printl("FORGE_CAP_GR " + NetProps.GetPropInt(Entities.FindByClassname(null, "tf_gamerules"), "m_iRoundState") '
        '+ " " + NetProps.GetPropInt(Entities.FindByClassname(null, "tf_gamerules"), "m_iWinningTeam"))'
    )
    cmds.append(f"echo {end_m}")
    cfg: Path | None = None
    try:
        cfg = _send_hijack_cfg(install, cmds)
        region = reader.poll_region(begin_m, end_m, timeout=timeout)
        if region is None:
            return False
        for line in region:
            m_cp = _FORGE_CAP_CP_RE.search(line)
            if m_cp and int(m_cp.group(1)) == 3:
                return True
            m_gr = _FORGE_CAP_GR_RE.search(line)
            if m_gr and int(m_gr.group(1)) == 5 and int(m_gr.group(2)) == 3:
                return True
        return False
    except subprocess.TimeoutExpired:
        return False
    finally:
        _safe_unlink(cfg)


def _stop_ffmpeg_gracefully(proc: subprocess.Popen[bytes], *, timeout: float = 10.0) -> None:
    try:
        if proc.poll() is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write(b"q\n")
                proc.stdin.flush()
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass


DIRECTIONAL_YAW_OFFSETS: dict[str, float] = {
    "forward": 0.0,
    "right": -90.0,
    "back": 180.0,
    "left": 90.0,
}
VALID_PAYLOAD_CAMERAS: tuple[str, ...] = ("chase", "director", "forward", "right", "back", "left")


def _write_vscript_cart_cam(
    install: TF2Install,
    *,
    token: str,
    train_name: str,
    yaw_offset: float,
    cam_z: float = 115.0,
    cam_pitch: float = 8.0,
) -> tuple[str, Path]:
    """Write a temporary 66Hz VScript Think attaching the human spectator above `train_name`."""
    vscript_dir = install.tf_dir / "scripts" / "vscripts"
    vscript_dir.mkdir(parents=True, exist_ok=True)
    script_stem = f"tf2_forge_cam_{token}"
    script_path = vscript_dir / f"{script_stem}.nut"
    safe_train = train_name.replace('"', "").replace(";", "")
    code = (
        f'::FORGE_CAM_YAW <- {yaw_offset:.3f};\n'
        f'::FORGE_CAM_Z <- {cam_z:.3f};\n'
        f'::FORGE_CAM_PITCH <- {cam_pitch:.3f};\n'
        f'::FORGE_CAM_TRAIN <- "{safe_train}";\n'
        "function ForgeCamThink() {\n"
        "    local t = Entities.FindByName(null, ::FORGE_CAM_TRAIN);\n"
        "    local p = GetListenServerHost();\n"
        "    if (t && p) {\n"
        "        local org = t.GetOrigin();\n"
        "        local ang = t.GetAbsAngles();\n"
        "        p.SetAbsOrigin(org + Vector(0, 0, ::FORGE_CAM_Z));\n"
        "        p.SnapEyeAngles(QAngle(::FORGE_CAM_PITCH, ang.y + ::FORGE_CAM_YAW, 0));\n"
        "    }\n"
        "    return 0.015;\n"
        "}\n"
        "local host = Entities.FindByName(null, ::FORGE_CAM_TRAIN);\n"
        "if (host) {\n"
        "    host.ValidateScriptScope();\n"
        "    host.GetScriptScope().ForgeCamThink <- ForgeCamThink;\n"
        '    AddThinkToEnt(host, "ForgeCamThink");\n'
        "}\n"
    )
    script_path.write_text(code, encoding="ascii")
    return script_stem, script_path


def capture_payload_run(
    install: TF2Install,
    map_name: str,
    *,
    camera_mode: str = "chase",
    cappers: int = 3,
    timescale: float = 1.5,
    fps: int = 60,
    max_duration: float = 95.0,
    no_hud: bool | None = None,
    reload_map: bool = True,
    allow_reteleport: bool | None = None,
    out_path: str | Path | None = None,
    window_title: str = DEFAULT_TF2_WINDOW_TITLE,
    cam_height: float | None = None,
) -> PayloadRunResult:
    """Record a full-map 60 FPS Payload capping run from start through final checkpoint.

    Works on both custom `tf2-forge` Payload maps and stock Valve Payload maps
    (`pl_frontier_final`, `pl_odyssey`, `pl_upward`, etc.) by auto-discovering the cart,
    checkpoints, timer, and track polyline directly from the `.bsp`.

    Camera modes:
      - `"chase"`: 3rd-person spectator chase cam (`spec_mode 5`) locked onto a BLU puppet
        bot riding & genuinely capping the cart (proves BLU can cap every checkpoint).
      - `"director"`: Auto-director elevated broadcast camera cutting along unobstructed
        track-corridor vistas as the BLU bot pushes the cart through the entire map.
      - `"forward" | "right" | "back" | "left"`: 66Hz VScript-tracked camera centered
        right above the capping player/cart looking in that direction relative to cart heading.
    """
    if camera_mode not in VALID_PAYLOAD_CAMERAS:
        raise ValueError(f"camera_mode must be one of {VALID_PAYLOAD_CAMERAS}, got {camera_mode!r}.")
    if not (1 <= cappers <= 3):
        raise ValueError(f"cappers must be 1..3, got {cappers}.")
    if not math.isfinite(timescale) or timescale < 0.5 or timescale > 6.0:
        raise ValueError(f"timescale must be between 0.5 and 6.0, got {timescale!r}.")
    if not (1 <= fps <= 60):
        raise ValueError(f"fps must be between 1 and 60, got {fps}.")
    if not math.isfinite(max_duration) or max_duration < 5.0 or max_duration > 360.0:
        raise ValueError(f"max_duration must be between 5 and 360 seconds, got {max_duration!r}.")
    if cam_height is not None and not math.isfinite(cam_height):
        raise ValueError(f"cam_height must be finite, got {cam_height!r}.")

    bsp_path = install.tf_dir / "maps" / f"{map_name}.bsp"
    payload_info = extract_bsp_payload_info(bsp_path)
    is_directional = camera_mode in DIRECTIONAL_YAW_OFFSETS
    effective_cam_height = (
        (176.0 if payload_info.has_flatbed else 140.0) if cam_height is None else float(cam_height)
    )
    effective_no_hud = (camera_mode != "chase") if no_hud is None else bool(no_hud)
    effective_reteleport = (not payload_info.has_flatbed) if allow_reteleport is None else bool(allow_reteleport)

    result = PayloadRunResult(
        ok=False,
        map_name=map_name,
        camera_mode=camera_mode,
        video_path=None,
        output_fps=fps,
        timescale=float(timescale),
        wall_duration_seconds=0.0,
        checkpoints_total=len(payload_info.checkpoints),
        note=(
            f"Full-map 60 FPS Payload capping run ({camera_mode} mode, {cappers} BLU capper bot(s), "
            f"{timescale:g}x timescale) via ffmpeg gdigrab."
        ),
    )

    if sys.platform != "win32":
        result.diagnostics.append(
            Diagnostic(
                code="UNSUPPORTED_PLATFORM",
                severity="error",
                stage="capture",
                message="Live 60 FPS payload-run recording via gdigrab is only supported on Windows.",
            )
        )
        return result

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        result.diagnostics.append(
            Diagnostic(
                code="FFMPEG_MISSING",
                severity="error",
                stage="encode",
                message="`ffmpeg` was not found on PATH; cannot record payload-run video.",
            )
        )
        return result

    if not is_tf2_running():
        result.diagnostics.append(
            Diagnostic(
                code="TF2_NOT_RUNNING",
                severity="error",
                stage="capture",
                message="Team Fortress 2 is not currently running.",
                next_action=f"Launch TF2 first with `tf2-forge play {map_name}`.",
            )
        )
        return result

    if reload_map:
        launch_res = launch_or_reload_map(install, map_name, cheats=True)
        if not launch_res.ok:
            result.diagnostics.extend(launch_res.diagnostics)
            return result

    cum = _polyline_cum_lengths(payload_info.path_points)
    total_len = max(1.0, cum[-1])
    cp_arcs = [(cp, cum[cp.path_index]) for cp in payload_info.checkpoints if 0 <= cp.path_index < len(cum)]
    stations = (
        plan_director_cameras(
            payload_info,
            **({"cam_height": float(cam_height)} if cam_height is not None else {}),
        )
        if camera_mode == "director"
        else []
    )

    token = uuid.uuid4().hex[:10]
    dest = _resolve_output_path(out_path, f"payload_{map_name}_{camera_mode}_{token}.mp4")
    tmp_mp4 = dest.with_name(f"{dest.stem}.forge_tmp.mp4")

    saved_hud: str | None = None
    saved_focus_sleep: str | None = None
    saved_timescale: str | None = None
    hud_changed = False
    focus_sleep_changed = False
    timescale_changed = False
    bots_spawned = False
    vscript_path: Path | None = None
    vscript_active = False
    cfgs: list[Path] = []
    ff_proc: subprocess.Popen[bytes] | None = None
    ff_log_fh = None
    ff_log_path: Path | None = None

    with tf2_hijack_lock(timeout=25.0):
        try:
            # Give large --profile final BSPs time for the local client to finish connecting
            # before sending `jointeam`/`mp_waitingforplayers_cancel` (server entities spawn
            # several seconds before local client signon completes!).
            if reload_map:
                time.sleep(15.0)
            # Wait until map entities are live (up to 25s after reload)
            load_deadline = time.monotonic() + (25.0 if reload_map else 4.0)
            cart_start_pos: Vec3 | None = None
            while time.monotonic() < load_deadline:
                cart_start_pos = _query_entity_origin(install, payload_info.train_name, timeout=1.5)
                if cart_start_pos is not None:
                    break
                time.sleep(0.5)

            if cart_start_pos is None:
                result.diagnostics.append(
                    Diagnostic(
                        code="MAP_LOAD_TIMEOUT",
                        severity="error",
                        stage="capture",
                        message=f"Could not locate cart entity `{payload_info.train_name}` in running TF2.",
                        next_action=f"Ensure `{map_name}` finished loading with `-condebug` enabled.",
                    )
                )
                return result

            saved_focus_sleep = _query_cvar(install, "engine_no_focus_sleep", timeout=2.0)
            saved_timescale = _query_cvar(install, "host_timescale", timeout=2.0)
            if effective_no_hud:
                saved_hud = _query_cvar(install, "cl_drawhud", timeout=2.5)
                if saved_hud is None:
                    result.restoration_status = "skipped_unverified"
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_QUERY_FAILED",
                            severity="warning",
                            stage="capture",
                            message="Could not read original `cl_drawhud`; keeping HUD unchanged.",
                        )
                    )

            # Step 1a: Join BLU briefly (unlocks local player out of `unassigned` info_observer_point on Valve maps!)
            # and spawn BLU puppet bots so the game enters Waiting-For-Players cleanly.
            step1_cmds = [
                "sv_cheats 1",
                "mp_allowspectators 1",
                "mp_teams_unbalance_limit 0",
                "mp_autoteambalance 0",
                "gameui_hide",
                "closed_htmlpage",
                "hidepanel info",
                "hidepanel mapinfo",
                "hidepanel team",
                "hidepanel class",
                "hidepanel class_blue",
                "hidepanel class_red",
                "jointeam blue",
                "joinclass scout",
                "bot_kick",
            ]
            for bi in range(1, cappers + 1):
                step1_cmds.append(f"bot -team blue -class heavy -name CartPusher{bi}")
            cfgs.append(_send_hijack_cfg(install, step1_cmds))
            bots_spawned = True
            time.sleep(1.8)

            # Step 1b: Now cancel Waiting-For-Players so the round resets into Setup
            cfgs.append(_send_hijack_cfg(install, ["mp_waitingforplayers_cancel 1"]))
            time.sleep(2.0)

            # Step 2: Skip pre-round setup timer cleanly if present (e.g. Frontier 70s, Odyssey 60s).
            # Use SetSetupTime 1 (never SetTime 1, which would end the main round if setup already finished!).
            if payload_info.setup_length > 0:
                setup_cmds: list[str] = ["sv_cheats 1", "gameui_hide"]
                if payload_info.timer_name:
                    setup_cmds.append(f"ent_fire {payload_info.timer_name} SetSetupTime 1")
                setup_cmds.append("ent_fire team_round_timer SetSetupTime 1")
                cfgs.append(_send_hijack_cfg(install, setup_cmds))
                time.sleep(2.4)

            ride_pos = _query_entity_origin(install, payload_info.ride_entity_name, timeout=1.5) or payload_info.ride_origin
            z_off = 54.0 if payload_info.has_flatbed else 76.0

            def _teleport_bots_to(anchor: Vec3) -> None:
                tcmds: list[str] = []
                for bi in range(1, cappers + 1):
                    # Slight spacing so multiple Heavies don't stack on identical origin
                    x_jit = (bi - 1) * 16.0 - (cappers - 1) * 8.0
                    tcmds.append(
                        f"bot_teleport CartPusher{bi} "
                        f"{_fmt_num(anchor[0] + x_jit)} {_fmt_num(anchor[1])} {_fmt_num(anchor[2] + z_off)} 0 0 0"
                    )
                cfgs.append(_send_hijack_cfg(install, tcmds))

            # Switch spectator & position initial camera
            cam_cmds = [
                "sv_cheats 1",
                "gameui_hide",
                "closed_htmlpage",
                "hidepanel info",
                "hidepanel mapinfo",
                "hidepanel team",
                "hidepanel class",
                "hidepanel class_blue",
                "hidepanel class_red",
                "jointeam spectator",
            ]
            if camera_mode == "chase":
                cam_cmds.extend(["spec_player CartPusher1", "spec_mode 5"])
            elif is_directional:
                cam_cmds.append("spec_mode 6")
            else:
                st0 = stations[0].pose
                cam_cmds.extend(
                    [
                        "spec_mode 6",
                        f"setpos {_fmt_num(st0.pos[0])} {_fmt_num(st0.pos[1])} {_fmt_num(st0.pos[2])}",
                        f"setang {_fmt_num(st0.angles[0])} {_fmt_num(st0.angles[1])} {_fmt_num(st0.angles[2])}",
                    ]
                )
            if saved_focus_sleep is not None and saved_focus_sleep != "0":
                cam_cmds.append("engine_no_focus_sleep 0")
                focus_sleep_changed = True
            if effective_no_hud and saved_hud is not None:
                cam_cmds.append("cl_drawhud 0")
                hud_changed = True
            cfgs.append(_send_hijack_cfg(install, cam_cmds))
            # Wait long enough for the BLU Scout -> Spectator suicide deathcam (~1.2s) to finish
            # before locking `spec_mode 6` / VScript or `spec_mode 5`!
            time.sleep(1.7)

            # Re-assert spectator camera after deathcam settle & drop bots onto the cart!
            if camera_mode == "chase":
                cfgs.append(
                    _send_hijack_cfg(
                        install,
                        [
                            "gameui_hide",
                            "closed_htmlpage",
                            "hidepanel info",
                            "hidepanel mapinfo",
                            "hidepanel team",
                            "hidepanel class",
                "hidepanel class_blue",
                "hidepanel class_red",
                            "jointeam spectator",
                            "spec_player CartPusher1",
                            "spec_mode 5",
                        ],
                    )
                )
            elif is_directional:
                vscript_stem, vscript_path = _write_vscript_cart_cam(
                    install,
                    token=token,
                    train_name=payload_info.ride_entity_name,
                    yaw_offset=DIRECTIONAL_YAW_OFFSETS[camera_mode],
                    cam_z=effective_cam_height,
                )
                cfgs.append(
                    _send_hijack_cfg(
                        install,
                        ["gameui_hide", "jointeam spectator", "spec_mode 6", f"script_execute {vscript_stem}"],
                    )
                )
                vscript_active = True
                time.sleep(0.35)
                cfgs.append(_send_hijack_cfg(install, ["gameui_hide", "spec_mode 6"]))
            else:
                st0 = stations[0].pose
                cfgs.append(
                    _send_hijack_cfg(
                        install,
                        [
                            "gameui_hide",
                            "closed_htmlpage",
                            "hidepanel info",
                            "hidepanel mapinfo",
                            "jointeam spectator",
                            "spec_mode 6",
                            f"setpos {_fmt_num(st0.pos[0])} {_fmt_num(st0.pos[1])} {_fmt_num(st0.pos[2])}",
                            f"setang {_fmt_num(st0.angles[0])} {_fmt_num(st0.angles[1])} {_fmt_num(st0.angles[2])}",
                        ],
                    )
                )
                time.sleep(0.25)
                cfgs.append(
                    _send_hijack_cfg(
                        install,
                        [
                            "gameui_hide",
                            "spec_mode 6",
                            f"setpos {_fmt_num(st0.pos[0])} {_fmt_num(st0.pos[1])} {_fmt_num(st0.pos[2])}",
                            f"setang {_fmt_num(st0.angles[0])} {_fmt_num(st0.angles[1])} {_fmt_num(st0.angles[2])}",
                        ],
                    )
                )
                result.camera_cuts = 1

            _teleport_bots_to(ride_pos)
            if abs(timescale - 1.0) > 1e-3:
                cfgs.append(_send_hijack_cfg(install, [f"host_timescale {_fmt_num(timescale)}"]))
                timescale_changed = True

            # Start continuous 60 FPS ffmpeg gdigrab recording (log stderr to file to avoid pipe deadlock)
            dest.parent.mkdir(parents=True, exist_ok=True)
            ff_log_path = tmp_mp4.with_suffix(".ffmpeg.log")
            resolved_title = _resolve_tf2_window_title(window_title)
            ff_cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "warning",
                "-f",
                "gdigrab",
                "-framerate",
                str(fps),
                "-i",
                f"title={resolved_title}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_mp4),
            ]
            ff_log_fh = ff_log_path.open("wb")
            ff_proc = subprocess.Popen(
                ff_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=ff_log_fh,
            )

            t_start = time.monotonic()
            last_move_time = t_start
            last_reteleport_time = t_start
            last_pos: Vec3 = cart_start_pos
            cur_station_idx = 0
            reached_cp_set: set[str] = set()
            goal_pos = payload_info.path_points[-1]
            goal_reached_at: float | None = None
            post_goal_tail = 3.0

            while True:
                now = time.monotonic()
                elapsed = now - t_start
                if elapsed >= max_duration:
                    break
                if goal_reached_at is not None and (now - goal_reached_at) >= post_goal_tail:
                    break
                if ff_proc.poll() is not None:
                    break

                cur_pos = _query_entity_origin(install, payload_info.train_name, timeout=1.2)
                if cur_pos is not None:
                    moved = math.sqrt(
                        (cur_pos[0] - last_pos[0]) ** 2
                        + (cur_pos[1] - last_pos[1]) ** 2
                        + (cur_pos[2] - last_pos[2]) ** 2
                    )
                    if moved > 12.0:
                        last_move_time = now
                        last_pos = cur_pos
                    result.last_cart_pos = cur_pos

                    s_cur, _ = _project_point_onto_polyline(payload_info.path_points, cum, cur_pos)
                    pct = min(100.0, (s_cur / total_len) * 100.0)
                    if pct > result.progress_percent:
                        result.progress_percent = pct

                    for cp, cp_arc in cp_arcs:
                        if cp.cp_name not in reached_cp_set:
                            d_cp = math.sqrt(
                                (cur_pos[0] - cp.pos[0]) ** 2
                                + (cur_pos[1] - cp.pos[1]) ** 2
                                + (cur_pos[2] - cp.pos[2]) ** 2
                            )
                            if d_cp <= 180.0 or s_cur >= cp_arc - 60.0:
                                reached_cp_set.add(cp.cp_name)
                                result.checkpoints_reached.append(cp.cp_name)

                    # Auto-director broadcast camera cuts as cart enters next zone
                    if camera_mode == "director" and stations:
                        target_idx = cur_station_idx
                        for st in stations:
                            if s_cur >= st.start_dist - 40.0:
                                target_idx = st.index
                        if target_idx > cur_station_idx:
                            cur_station_idx = target_idx
                            st_pose = stations[cur_station_idx].pose
                            # Aim directly at the cart's current position from the new station if far enough
                            if math.hypot(cur_pos[0] - st_pose.pos[0], cur_pos[1] - st_pose.pos[1]) > 48.0:
                                aim = compute_look_at_angles(
                                    st_pose.pos, (cur_pos[0], cur_pos[1], cur_pos[2] + 48.0)
                                )
                            else:
                                aim = st_pose.angles
                            cfgs.append(
                                _send_hijack_cfg(
                                    install,
                                    [
                                        "gameui_hide",
                                        "spec_mode 6",
                                        f"setpos {_fmt_num(st_pose.pos[0])} {_fmt_num(st_pose.pos[1])} {_fmt_num(st_pose.pos[2])}",
                                        f"setang {_fmt_num(aim[0])} {_fmt_num(aim[1])} {_fmt_num(aim[2])}",
                                    ],
                                )
                            )
                            result.camera_cuts += 1

                    # Check goal arrival: verify live final capture / BLU round-win state via VScript
                    d_goal = math.sqrt(
                        (cur_pos[0] - goal_pos[0]) ** 2
                        + (cur_pos[1] - goal_pos[1]) ** 2
                        + (cur_pos[2] - goal_pos[2]) ** 2
                    )
                    if goal_reached_at is None:
                        result.progress_percent = min(result.progress_percent, 99.9)
                        if d_goal <= 192.0 or result.progress_percent >= 97.0:
                            final_cp = payload_info.checkpoints[-1] if payload_info.checkpoints else None
                            captured = _query_payload_goal_captured(
                                install,
                                final_cp.cp_name if final_cp is not None else None,
                                timeout=1.2,
                            )
                            if captured:
                                if final_cp is not None and final_cp.cp_name not in reached_cp_set:
                                    reached_cp_set.add(final_cp.cp_name)
                                    result.checkpoints_reached.append(final_cp.cp_name)
                                result.reached_goal = True
                                result.progress_percent = 100.0
                                goal_reached_at = now

                    # Stall detection & optional bot re-sync for narrow bomb carts
                    stall_secs = now - last_move_time
                    if goal_reached_at is None and stall_secs >= 14.0:
                        result.diagnostics.append(
                            Diagnostic(
                                code="CART_STALLED",
                                severity="error",
                                stage="capture",
                                message=(
                                    f"Cart stopped moving for {stall_secs:.1f}s near "
                                    f"({cur_pos[0]:.0f}, {cur_pos[1]:.0f}, {cur_pos[2]:.0f}) "
                                    f"({result.progress_percent:.1f}% progress)."
                                ),
                                next_action="Inspect geometry/trigger clearance or bot position at the stall coordinates.",
                            )
                        )
                        break
                    if goal_reached_at is None and effective_reteleport and stall_secs >= 3.0 and (now - last_reteleport_time) >= 3.0:
                        if result.progress_percent < 1.0 and payload_info.setup_length > 0:
                            cfgs.append(
                                _send_hijack_cfg(
                                    install,
                                    [
                                        "mp_waitingforplayers_cancel 1",
                                        "ent_fire team_round_timer SetSetupTime 1",
                                    ],
                                )
                            )
                        live_ride = _query_entity_origin(install, payload_info.ride_entity_name, timeout=1.0) or cur_pos
                        _teleport_bots_to(live_ride)
                        result.bot_reteleports += 1
                        last_reteleport_time = now

                time.sleep(0.55)

            result.wall_duration_seconds = time.monotonic() - t_start
            _stop_ffmpeg_gracefully(ff_proc)
            ff_log_fh.close()
            ff_stderr = ff_log_path.read_text(encoding="utf-8", errors="replace").strip() if ff_log_path.is_file() else ""

            if ff_proc.returncode not in (0, 255) or not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
                _safe_unlink(tmp_mp4)
                _safe_unlink(ff_log_path)
                result.diagnostics.append(
                    Diagnostic(
                        code="REALTIME_CAPTURE_FAILED",
                        severity="error",
                        stage="capture",
                        message=f"ffmpeg gdigrab exited with code {ff_proc.returncode}: {ff_stderr[-500:]}",
                        next_action="Ensure TF2 is running in a visible unminimized window.",
                    )
                )
                return result

            _safe_unlink(ff_log_path)
            os.replace(tmp_mp4, dest)
            result.video_path = dest
            if not result.reached_goal:
                if not any(d.code == "CART_STALLED" for d in result.diagnostics):
                    result.diagnostics.append(
                        Diagnostic(
                            code="PAYLOAD_RUN_INCOMPLETE",
                            severity="error",
                            stage="capture",
                            message=(
                                f"Payload run ended at {result.progress_percent:.1f}% before final capture "
                                f"({len(result.checkpoints_reached)}/{result.checkpoints_total} checkpoints)."
                            ),
                            next_action="Increase --max-duration or --timescale, or inspect the retained video.",
                        )
                    )
                result.ok = False
                return result
            result.ok = True
            return result
        finally:
            if ff_proc is not None:
                _stop_ffmpeg_gracefully(ff_proc)
            if ff_log_fh is not None and not ff_log_fh.closed:
                ff_log_fh.close()
            _safe_unlink(ff_log_path)
            _safe_unlink(tmp_mp4)
            cleanup_cmds: list[str] = []
            if vscript_active:
                safe_ride = payload_info.ride_entity_name.replace('"', "").replace(";", "")
                cleanup_cmds.append(f'script AddThinkToEnt(Entities.FindByName(null, "{safe_ride}"), null)')
            if bots_spawned:
                cleanup_cmds.append("bot_kick")
            if timescale_changed:
                cleanup_cmds.append(f"host_timescale {saved_timescale or '1'}")
            if cleanup_cmds:
                try:
                    cfgs.append(_send_hijack_cfg(install, cleanup_cmds))
                except (subprocess.TimeoutExpired, OSError):
                    pass
            if focus_sleep_changed and saved_focus_sleep is not None:
                _restore_cvar(install, "engine_no_focus_sleep", saved_focus_sleep)
            if hud_changed and saved_hud is not None:
                result.restoration_status = _restore_cvar(install, "cl_drawhud", saved_hud)
                if result.restoration_status != "restored":
                    result.diagnostics.append(
                        Diagnostic(
                            code="CVAR_RESTORE_FAILED",
                            severity="warning",
                            stage="restore",
                            message=f"Failed to confirm restoration of `cl_drawhud {saved_hud}`.",
                        )
                    )
            _safe_unlink(vscript_path)
            for c in cfgs:
                _safe_unlink(c)


def capture_payload_surround(
    install: TF2Install,
    map_name: str,
    *,
    views: Sequence[str] = ("forward", "right", "back", "left"),
    out_dir: str | Path | None = None,
    cappers: int = 3,
    timescale: float = 3.0,
    fps: int = 60,
    max_duration: float = 120.0,
    no_hud: bool | None = True,
    allow_reteleport: bool | None = None,
    cam_height: float | None = None,
) -> list[PayloadRunResult]:
    """Record multiple separate 60 FPS full-map capping videos looking in each requested direction."""
    if not views:
        raise ValueError("views must contain at least one camera view.")
    invalid_views = [v for v in views if v not in VALID_PAYLOAD_CAMERAS]
    if invalid_views:
        raise ValueError(f"Invalid view(s) {invalid_views!r}; expected entries from {VALID_PAYLOAD_CAMERAS}.")
    base_dir = Path(out_dir).resolve() if out_dir is not None else (Path("build") / "captures" / f"{map_name}_surround").resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    results: list[PayloadRunResult] = []
    for view in views:
        out_file = base_dir / f"{map_name}_{view}.mp4"
        res = capture_payload_run(
            install,
            map_name,
            camera_mode=view,
            cappers=cappers,
            timescale=timescale,
            fps=fps,
            max_duration=max_duration,
            no_hud=no_hud,
            reload_map=True,
            allow_reteleport=allow_reteleport,
            out_path=out_file,
            cam_height=cam_height,
        )
        results.append(res)
    return results
