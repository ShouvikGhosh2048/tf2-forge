"""SteamCMD TF2 Dedicated Server (`srcds`) installer, process manager, and map sync.

Provides zero-dependency management of a local TF2 Dedicated Server (Steam App ID `232250`):
- Auto-discovers SteamCMD and existing TF2 Dedicated Server installs.
- Installs/updates TF2 Dedicated Server via SteamCMD (`+login anonymous +app_update 232250`).
- Launches `srcds` with generated config + RCON enabled, waits for RCON readiness, and stores
  managed state so `server status`, `server rcon`, `server sync`, and `server stop` work seamlessly.
- Stops servers gracefully via RCON `quit` first and never touches TF2 game client processes.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tf2_forge.config import STEAM_CANDIDATE_ROOTS, TF2Install, _steam_library_paths
from tf2_forge.maps.compiler import safe_install_bsp
from tf2_forge.maps.validate import Diagnostic
from tf2_forge.server.launcher import BOT_DIFFICULTY_VALUE, BotDifficulty
from tf2_forge.server.rcon import RCONClient, RCONError, ServerStatus

TF2_DS_APP_ID = "232250"
TF2_DS_DIR_NAME = "Team Fortress 2 Dedicated Server"
STEAMCMD_WIN_URL = "https://steamcdn-a.akamaihd.net/client/installer/steamcmd.zip"
SERVER_CFG_NAME = "tf2_forge_server.cfg"
DEFAULT_RCON_HOST = "127.0.0.1"
DEFAULT_RCON_PORT = 27015
DEFAULT_SERVER_STATE_PATH = Path(tempfile.gettempdir()) / "tf2_forge_dedicated_server.json"


def default_steamcmd_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "tf2-forge" / "steamcmd"
    return Path.home() / ".local" / "share" / "tf2-forge" / "steamcmd"


def default_dedicated_server_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "tf2-forge" / "tf2_ds"
    return Path.home() / ".local" / "share" / "tf2-forge" / "tf2_ds"


def find_steamcmd(explicit: str | Path | None = None) -> Path | None:
    """Locate `steamcmd.exe` (Windows) or `steamcmd.sh` / `steamcmd` (POSIX)."""
    exe_names = ("steamcmd.exe",) if sys.platform == "win32" else ("steamcmd.sh", "steamcmd")
    candidates: list[Path] = []

    if explicit is not None:
        p = Path(explicit)
        candidates.append(p)
        if p.is_dir():
            candidates.extend(p / name for name in exe_names)

    env_val = os.environ.get("STEAMCMD_PATH")
    if env_val:
        ep = Path(env_val)
        candidates.append(ep)
        if ep.is_dir():
            candidates.extend(ep / name for name in exe_names)

    for name in exe_names:
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    default_dir = default_steamcmd_dir()
    candidates.extend(default_dir / name for name in exe_names)

    if sys.platform == "win32":
        candidates.extend(
            [
                Path(r"C:\steamcmd\steamcmd.exe"),
                Path(r"C:\Tools\steamcmd\steamcmd.exe"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/games/steamcmd"),
                Path("/usr/local/bin/steamcmd"),
                Path.home() / "steamcmd" / "steamcmd.sh",
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def srcds_executable(ds_dir: Path) -> Path | None:
    """Locate the TF2 Dedicated Server executable inside `ds_dir`."""
    names = ("srcds_win64.exe", "srcds.exe") if sys.platform == "win32" else ("srcds_run", "srcds_linux64", "srcds_linux")
    for name in names:
        candidate = ds_dir / name
        if candidate.is_file():
            return candidate
    return None


def find_dedicated_server(explicit: str | Path | None = None) -> Path | None:
    """Locate an installed TF2 Dedicated Server directory containing `srcds`."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))

    env_val = os.environ.get("TF2_DS_DIR")
    if env_val:
        candidates.append(Path(env_val))

    candidates.append(default_dedicated_server_dir())
    if sys.platform == "win32":
        candidates.append(Path(r"C:\tf2_ds"))
        candidates.append(Path(r"C:\steamcmd\tf2_ds"))

    for lib in _steam_library_paths():
        candidates.append(lib / "steamapps" / "common" / TF2_DS_DIR_NAME)
    for root in STEAM_CANDIDATE_ROOTS:
        candidates.append(root / "steamapps" / "common" / TF2_DS_DIR_NAME)

    for candidate in candidates:
        if candidate.is_dir() and (candidate / "tf").is_dir() and srcds_executable(candidate) is not None:
            return candidate.resolve()
    return None


@dataclass(slots=True)
class ManagedServerState:
    """Persisted runtime metadata for a `tf2-forge`-managed dedicated server."""

    pid: int
    host: str
    port: int
    rcon_password: str
    map_name: str
    ds_dir: str
    log_path: str | None = None
    started_at: float = 0.0

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "host": self.host,
            "port": self.port,
            "rcon_password": self.rcon_password,
            "map_name": self.map_name,
            "ds_dir": self.ds_dir,
            "log_path": self.log_path,
            "started_at": self.started_at,
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize without exposing the RCON password."""
        return {
            "pid": self.pid,
            "host": self.host,
            "port": self.port,
            "has_rcon_password": bool(self.rcon_password),
            "map_name": self.map_name,
            "ds_dir": self.ds_dir,
            "log_path": self.log_path,
            "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManagedServerState:
        return cls(
            pid=int(data["pid"]),
            host=str(data.get("host", DEFAULT_RCON_HOST)),
            port=int(data.get("port", DEFAULT_RCON_PORT)),
            rcon_password=str(data.get("rcon_password", "")),
            map_name=str(data.get("map_name", "")),
            ds_dir=str(data.get("ds_dir", "")),
            log_path=str(data["log_path"]) if data.get("log_path") else None,
            started_at=float(data.get("started_at", 0.0)),
        )


def load_server_state(state_path: Path = DEFAULT_SERVER_STATE_PATH) -> ManagedServerState | None:
    if not state_path.is_file():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "pid" not in data:
            return None
        return ManagedServerState.from_dict(data)
    except (OSError, ValueError, KeyError):
        return None


def save_server_state(state: ManagedServerState, state_path: Path = DEFAULT_SERVER_STATE_PATH) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_name(f"{state_path.name}.{os.getpid()}.tmp")
    payload = json.dumps(state.to_storage_dict(), indent=2)
    try:
        if sys.platform != "win32":
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
        else:
            tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, state_path)
    except OSError:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def clear_server_state(state_path: Path = DEFAULT_SERVER_STATE_PATH) -> None:
    try:
        if state_path.is_file():
            state_path.unlink()
    except OSError:
        pass


def is_srcds_pid_running(pid: int) -> bool:
    """Return True if `pid` is alive and (on Windows) belongs to a `srcds` process."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
        out = (proc.stdout or "").strip()
        if not out or "no tasks are running" in out.lower():
            return False
        # Verify the image name is srcds* so PID reuse can never match another process.
        first_col = out.split(",", 1)[0].strip().strip('"').lower()
        return first_col.startswith("srcds")
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _download_steamcmd_windows(target_dir: Path) -> Path:
    """Download and safely extract official Windows SteamCMD zip into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "steamcmd.zip"
    try:
        with urllib.request.urlopen(STEAMCMD_WIN_URL, timeout=60) as resp, zip_path.open("wb") as out:
            shutil.copyfileobj(resp, out)
        resolved_root = target_dir.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                dest = (resolved_root / member.filename).resolve()
                if resolved_root != dest and resolved_root not in dest.parents:
                    raise ValueError(f"Unsafe zip path outside target dir: {member.filename}")
            zf.extractall(resolved_root)
    finally:
        try:
            if zip_path.exists():
                zip_path.unlink()
        except OSError:
            pass
    exe = target_dir / "steamcmd.exe"
    if not exe.is_file():
        raise FileNotFoundError(f"steamcmd.exe was not found after extracting into {target_dir}.")
    return exe.resolve()


@dataclass(slots=True)
class DedicatedInstallResult:
    """Structured result for `tf2-forge server install`."""

    ok: bool
    steamcmd_path: Path | None
    ds_dir: Path
    srcds_path: Path | None = None
    return_code: int = 0
    command: list[str] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "steamcmd_path": str(self.steamcmd_path) if self.steamcmd_path else None,
            "ds_dir": str(self.ds_dir),
            "srcds_path": str(self.srcds_path) if self.srcds_path else None,
            "return_code": self.return_code,
            "command": self.command,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def install_dedicated_server(
    *,
    ds_dir: Path | None = None,
    steamcmd_path: Path | None = None,
    download_steamcmd: bool = True,
    validate: bool = True,
    timeout: float = 1800.0,
) -> DedicatedInstallResult:
    """Install or update TF2 Dedicated Server (App ID 232250) using SteamCMD."""
    target_dir = (ds_dir or default_dedicated_server_dir()).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    scmd = find_steamcmd(steamcmd_path)
    if scmd is None:
        if download_steamcmd and sys.platform == "win32":
            try:
                scmd = _download_steamcmd_windows(default_steamcmd_dir())
            except Exception as exc:
                return DedicatedInstallResult(
                    ok=False,
                    steamcmd_path=None,
                    ds_dir=target_dir,
                    diagnostics=[
                        Diagnostic(
                            code="STEAMCMD_DOWNLOAD_FAILED",
                            severity="error",
                            stage="server",
                            message=f"Failed to download SteamCMD: {exc}",
                            next_action="Download SteamCMD manually and pass `--steamcmd <path>`.",
                        )
                    ],
                )
        else:
            return DedicatedInstallResult(
                ok=False,
                steamcmd_path=None,
                ds_dir=target_dir,
                diagnostics=[
                    Diagnostic(
                        code="STEAMCMD_NOT_FOUND",
                        severity="error",
                        stage="server",
                        message="Could not locate SteamCMD.",
                        next_action="Install SteamCMD and pass `--steamcmd <path>` or set STEAMCMD_PATH.",
                    )
                ],
            )

    cmd = [
        str(scmd),
        "+force_install_dir",
        str(target_dir),
        "+login",
        "anonymous",
        "+app_update",
        TF2_DS_APP_ID,
    ]
    if validate:
        cmd.append("validate")
    cmd.append("+quit")

    proc = subprocess.run(cmd, check=False, timeout=timeout)
    srcds = srcds_executable(target_dir)
    ok = proc.returncode == 0 and srcds is not None
    diags: list[Diagnostic] = []
    if not ok:
        diags.append(
            Diagnostic(
                code="SRCDS_INSTALL_FAILED",
                severity="error",
                stage="server",
                message=f"SteamCMD exited with code {proc.returncode}; srcds executable found={srcds is not None}.",
                next_action="Check network connectivity and disk space (~15 GB required for TF2 Dedicated Server).",
            )
        )

    return DedicatedInstallResult(
        ok=ok,
        steamcmd_path=scmd,
        ds_dir=target_dir,
        srcds_path=srcds,
        return_code=proc.returncode,
        command=cmd,
        diagnostics=diags,
    )


def _write_dedicated_cfg(
    ds_dir: Path,
    *,
    hostname: str,
    rcon_password: str,
    sv_lan: bool,
    cheats: bool,
    bots: int,
    difficulty: BotDifficulty,
) -> Path:
    cfg_dir = ds_dir / "tf" / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / SERVER_CFG_NAME

    lines = [
        "// Auto-generated by tf2-forge server start",
        f'hostname "{hostname}"',
        f'rcon_password "{rcon_password}"',
        "sv_rcon_whitelist_address 127.0.0.1",
        f"sv_lan {1 if sv_lan else 0}",
        f"sv_cheats {1 if cheats else 0}",
        "sv_pure 0",
        "mp_autoteambalance 0",
        "mp_teams_unbalance_limit 0",
    ]
    if bots > 0:
        lines.append(f"tf_bot_difficulty {BOT_DIFFICULTY_VALUE[difficulty]}")
        lines.append("tf_bot_quota_mode normal")
        lines.append(f"tf_bot_quota {bots}")
    else:
        lines.append("tf_bot_quota 0")

    text = "\n".join(lines) + "\n"
    if sys.platform != "win32":
        fd = os.open(cfg_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


def sync_map_to_dedicated_server(
    ds_dir: Path,
    map_name: str,
    *,
    bsp_path: Path | None = None,
    nav_path: Path | None = None,
    client_install: TF2Install | None = None,
    rcon_host: str | None = None,
    rcon_port: int | None = None,
    rcon_password: str | None = None,
    changelevel: bool = False,
) -> dict[str, Any]:
    """Copy a map's `.bsp` (and `.nav` if available) into a dedicated server and optionally `changelevel`."""
    ds_maps = ds_dir / "tf" / "maps"
    ds_maps.mkdir(parents=True, exist_ok=True)
    diagnostics: list[Diagnostic] = []

    src_bsp = bsp_path
    if src_bsp is None and client_install is not None:
        candidate = client_install.maps_dir / f"{map_name}.bsp"
        if candidate.is_file():
            src_bsp = candidate

    installed_bsp: Path | None = None
    if src_bsp is not None and src_bsp.is_file():
        dest_bsp = ds_maps / f"{map_name}.bsp"
        if src_bsp.resolve() != dest_bsp.resolve():
            safe_install_bsp(src_bsp, dest_bsp)
        installed_bsp = dest_bsp
    elif (ds_maps / f"{map_name}.bsp").is_file():
        installed_bsp = ds_maps / f"{map_name}.bsp"
    else:
        diagnostics.append(
            Diagnostic(
                code="DS_MAP_BSP_MISSING",
                severity="error",
                stage="server",
                message=f"Could not find {map_name}.bsp to sync into {ds_maps}.",
                next_action="Pass a compiled .bsp or Python map script, or install the map in TF2 first.",
            )
        )
        return {
            "ok": False,
            "map_name": map_name,
            "installed_bsp_path": None,
            "installed_nav_path": None,
            "changed_level": False,
            "diagnostics": [d.to_dict() for d in diagnostics],
        }

    src_nav = nav_path
    if src_nav is None and src_bsp is not None:
        sibling = src_bsp.with_suffix(".nav")
        if sibling.is_file():
            src_nav = sibling
    if src_nav is None and client_install is not None:
        client_nav = client_install.maps_dir / f"{map_name}.nav"
        if client_nav.is_file():
            src_nav = client_nav

    installed_nav: Path | None = None
    if src_nav is not None and src_nav.is_file():
        dest_nav = ds_maps / f"{map_name}.nav"
        if src_nav.resolve() != dest_nav.resolve():
            tmp_nav = dest_nav.with_name(f"{dest_nav.name}.forge_tmp")
            try:
                shutil.copy2(src_nav, tmp_nav)
                os.replace(tmp_nav, dest_nav)
            except OSError:
                try:
                    if tmp_nav.exists():
                        tmp_nav.unlink()
                except OSError:
                    pass
                raise
        installed_nav = dest_nav

    changed_level = False
    if changelevel:
        if rcon_host and rcon_port and rcon_password is not None:
            try:
                with RCONClient(host=rcon_host, port=rcon_port, password=rcon_password, timeout=6.0) as client:
                    client.execute(f"changelevel {map_name}")
                changed_level = True
            except RCONError as exc:
                diagnostics.append(
                    Diagnostic(
                        code="RCON_CHANGELEVEL_FAILED",
                        severity="warning",
                        stage="server",
                        message=f"Synced map files, but RCON `changelevel {map_name}` failed: {exc}",
                    )
                )
        else:
            diagnostics.append(
                Diagnostic(
                    code="RCON_NOT_CONFIGURED",
                    severity="warning",
                    stage="server",
                    message="Synced map files, but could not run `changelevel` without active RCON credentials.",
                )
            )

    return {
        "ok": True,
        "map_name": map_name,
        "installed_bsp_path": str(installed_bsp) if installed_bsp else None,
        "installed_nav_path": str(installed_nav) if installed_nav else None,
        "changed_level": changed_level,
        "diagnostics": [d.to_dict() for d in diagnostics],
    }


@dataclass(slots=True)
class DedicatedServerResult:
    """Structured result for `server start` and `server stop`."""

    ok: bool
    action: str  # "start" | "stop"
    state: ManagedServerState | None = None
    rcon_ready: bool = False
    server_status: ServerStatus | None = None
    command: list[str] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "server": self.state.to_public_dict() if self.state else None,
            "rcon_ready": self.rcon_ready,
            "status": self.server_status.to_dict() if self.server_status else None,
            "command": self.command,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def _redact_command(cmd: list[str], secret: str) -> list[str]:
    if not secret:
        return list(cmd)
    redacted: list[str] = []
    redact_next = False
    for token in cmd:
        if redact_next:
            redacted.append("<REDACTED>")
            redact_next = False
        elif token.lower() == "+rcon_password":
            redacted.append(token)
            redact_next = True
        else:
            redacted.append(token)
    return redacted


def start_dedicated_server(
    map_name: str,
    *,
    ds_dir: Path | None = None,
    bsp_path: Path | None = None,
    nav_path: Path | None = None,
    client_install: TF2Install | None = None,
    host: str = DEFAULT_RCON_HOST,
    port: int = DEFAULT_RCON_PORT,
    rcon_password: str | None = None,
    hostname: str = "TF2 Forge Local Server",
    maxplayers: int = 24,
    bots: int = 0,
    difficulty: BotDifficulty = "normal",
    cheats: bool = False,
    sv_lan: bool = True,
    insecure: bool = False,
    wait_ready: bool = True,
    ready_timeout: float = 35.0,
    log_dir: Path | None = None,
    state_path: Path = DEFAULT_SERVER_STATE_PATH,
) -> DedicatedServerResult:
    """Start a local TF2 Dedicated Server (`srcds`) with RCON enabled."""
    existing = load_server_state(state_path)
    if existing is not None and is_srcds_pid_running(existing.pid):
        return DedicatedServerResult(
            ok=False,
            action="start",
            state=existing,
            diagnostics=[
                Diagnostic(
                    code="SERVER_ALREADY_RUNNING",
                    severity="error",
                    stage="server",
                    message=(
                        f"A managed TF2 dedicated server is already running (PID {existing.pid}) "
                        f"on {existing.host}:{existing.port} ({existing.map_name})."
                    ),
                    next_action="Stop it first with `tf2-forge server stop` or switch maps with `tf2-forge server sync`.",
                )
            ],
        )

    resolved_ds = find_dedicated_server(ds_dir)
    if resolved_ds is None:
        return DedicatedServerResult(
            ok=False,
            action="start",
            diagnostics=[
                Diagnostic(
                    code="SRCDS_NOT_FOUND",
                    severity="error",
                    stage="server",
                    message="Could not locate a TF2 Dedicated Server (`srcds`) installation.",
                    next_action=(
                        "Install one via `tf2-forge server install` (requires SteamCMD & ~15 GB disk), "
                        "or pass `--ds-dir <path>` / set `TF2_DS_DIR`."
                    ),
                )
            ],
        )

    srcds = srcds_executable(resolved_ds)
    assert srcds is not None

    # Sync custom .bsp / .nav into the dedicated server if provided or present in client install.
    sync_res = sync_map_to_dedicated_server(
        resolved_ds,
        map_name,
        bsp_path=bsp_path,
        nav_path=nav_path,
        client_install=client_install,
    )
    if not sync_res["ok"]:
        return DedicatedServerResult(
            ok=False,
            action="start",
            diagnostics=[
                Diagnostic(
                    code="DS_MAP_BSP_MISSING",
                    severity="error",
                    stage="server",
                    message=f"Map `{map_name}.bsp` is not present in {resolved_ds / 'tf' / 'maps'}.",
                    next_action="Pass a Python map script or .bsp, or build & install the map first.",
                )
            ],
        )

    pw = rcon_password if rcon_password is not None else secrets.token_urlsafe(12)
    _write_dedicated_cfg(
        resolved_ds,
        hostname=hostname,
        rcon_password=pw,
        sv_lan=sv_lan,
        cheats=cheats,
        bots=bots,
        difficulty=difficulty,
    )

    cmd = [
        str(srcds),
        "-console",
        "-game",
        "tf",
        "-usercon",
        "+ip",
        host,
        "-port",
        str(port),
        "+maxplayers",
        str(maxplayers),
        "+sv_pure",
        "0",
        "+sv_lan",
        "1" if sv_lan else "0",
        "+rcon_password",
        pw,
        "+map",
        map_name,
        "+exec",
        SERVER_CFG_NAME,
    ]
    if insecure:
        cmd.append("-insecure")

    out_log_dir = log_dir if log_dir is not None else (Path("build") / "server")
    out_log_dir.mkdir(parents=True, exist_ok=True)
    log_path = (out_log_dir / f"srcds_{port}.log").resolve()

    log_file = log_path.open("w", encoding="utf-8")
    try:
        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        proc = subprocess.Popen(
            cmd,
            cwd=str(resolved_ds),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    finally:
        log_file.close()

    state = ManagedServerState(
        pid=proc.pid,
        host=host,
        port=port,
        rcon_password=pw,
        map_name=map_name,
        ds_dir=str(resolved_ds),
        log_path=str(log_path),
        started_at=time.time(),
    )
    save_server_state(state, state_path)

    rcon_ready = False
    server_status: ServerStatus | None = None
    diagnostics: list[Diagnostic] = []

    if wait_ready:
        deadline = time.monotonic() + max(5.0, ready_timeout)
        while time.monotonic() < deadline:
            if isinstance(proc.poll(), int) or not is_srcds_pid_running(proc.pid):
                clear_server_state(state_path)
                diagnostics.append(
                    Diagnostic(
                        code="SRCDS_EXITED_EARLY",
                        severity="error",
                        stage="server",
                        message=f"Dedicated server (PID {proc.pid}) exited before RCON became ready.",
                        next_action=f"Inspect server log at {log_path}.",
                    )
                )
                return DedicatedServerResult(
                    ok=False,
                    action="start",
                    state=state,
                    command=_redact_command(cmd, pw),
                    diagnostics=diagnostics,
                )
            try:
                with RCONClient(host=host, port=port, password=pw, timeout=2.0) as client:
                    server_status = client.get_status()
                rcon_ready = True
                break
            except RCONError:
                time.sleep(0.75)

        if not rcon_ready:
            diagnostics.append(
                Diagnostic(
                    code="SRCDS_RCON_WAIT_TIMEOUT",
                    severity="warning",
                    stage="server",
                    message=(
                        f"Dedicated server (PID {proc.pid}) is running, but RCON did not respond on "
                        f"{host}:{port} within {ready_timeout:.0f}s."
                    ),
                    next_action=f"Check {log_path} or retry `tf2-forge server status` shortly.",
                )
            )

    return DedicatedServerResult(
        ok=True,
        action="start",
        state=state,
        rcon_ready=rcon_ready,
        server_status=server_status,
        command=_redact_command(cmd, pw),
        diagnostics=diagnostics,
    )


def stop_dedicated_server(
    *,
    timeout: float = 10.0,
    force: bool = False,
    state_path: Path = DEFAULT_SERVER_STATE_PATH,
) -> DedicatedServerResult:
    """Gracefully stop the managed TF2 Dedicated Server via RCON `quit`."""
    state = load_server_state(state_path)
    if state is None:
        return DedicatedServerResult(
            ok=False,
            action="stop",
            diagnostics=[
                Diagnostic(
                    code="SERVER_NOT_RUNNING",
                    severity="error",
                    stage="server",
                    message="No managed TF2 dedicated server state found.",
                    next_action="Start a dedicated server with `tf2-forge server start <map>`.",
                )
            ],
        )

    if not is_srcds_pid_running(state.pid):
        clear_server_state(state_path)
        return DedicatedServerResult(
            ok=True,
            action="stop",
            state=state,
            diagnostics=[
                Diagnostic(
                    code="SERVER_ALREADY_STOPPED",
                    severity="warning",
                    stage="server",
                    message=f"Managed server PID {state.pid} was already exited; cleaned up stale state.",
                )
            ],
        )

    diagnostics: list[Diagnostic] = []
    # Step 1: Always attempt graceful shutdown via RCON `quit`.
    try:
        with RCONClient(host=state.host, port=state.port, password=state.rcon_password, timeout=3.0) as client:
            client.execute("quit")
    except RCONError as exc:
        diagnostics.append(
            Diagnostic(
                code="RCON_QUIT_FAILED",
                severity="warning",
                stage="server",
                message=f"Could not deliver graceful RCON `quit`: {exc}",
            )
        )

    deadline = time.monotonic() + max(1.0, timeout)
    while time.monotonic() < deadline:
        if not is_srcds_pid_running(state.pid):
            clear_server_state(state_path)
            return DedicatedServerResult(ok=True, action="stop", state=state, diagnostics=diagnostics)
        time.sleep(0.3)

    if force and is_srcds_pid_running(state.pid):
        if sys.platform == "win32":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(state.pid), "/T", "/F"],
                    check=False,
                    capture_output=True,
                    timeout=10,
                )
            except (subprocess.TimeoutExpired, OSError):
                pass
        else:
            try:
                os.kill(state.pid, 15)
            except OSError:
                pass
        time.sleep(0.5)
        if not is_srcds_pid_running(state.pid):
            clear_server_state(state_path)
            return DedicatedServerResult(ok=True, action="stop", state=state, diagnostics=diagnostics)

    diagnostics.append(
        Diagnostic(
            code="SERVER_STOP_TIMEOUT",
            severity="error",
            stage="server",
            message=f"Managed dedicated server PID {state.pid} did not exit within {timeout:.1f}s.",
            next_action="Re-run with `tf2-forge server stop --force` to terminate the managed srcds process.",
        )
    )
    return DedicatedServerResult(ok=False, action="stop", state=state, diagnostics=diagnostics)


@dataclass(slots=True)
class DedicatedServerStatusResult:
    """Structured result for `tf2-forge server status`."""

    ok: bool
    managed_running: bool
    rcon_connected: bool
    host: str
    port: int
    steamcmd_path: Path | None = None
    ds_dir: Path | None = None
    state: ManagedServerState | None = None
    server_status: ServerStatus | None = None
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "managed_running": self.managed_running,
            "rcon_connected": self.rcon_connected,
            "host": self.host,
            "port": self.port,
            "steamcmd_path": str(self.steamcmd_path) if self.steamcmd_path else None,
            "ds_dir": str(self.ds_dir) if self.ds_dir else None,
            "server": self.state.to_public_dict() if self.state else None,
            "status": self.server_status.to_dict() if self.server_status else None,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def resolve_rcon_target(
    *,
    host: str | None = None,
    port: int | None = None,
    password: str | None = None,
    state_path: Path = DEFAULT_SERVER_STATE_PATH,
) -> tuple[str, int, str]:
    """Resolve RCON `(host, port, password)` from explicit args, env vars, or managed server state."""
    state = load_server_state(state_path)
    resolved_host = host or os.environ.get("TF2_FORGE_RCON_HOST") or (state.host if state else DEFAULT_RCON_HOST)
    env_port = (os.environ.get("TF2_FORGE_RCON_PORT") or "").strip()
    resolved_port = (
        port
        if port is not None
        else (int(env_port) if env_port.isdigit() else (state.port if state else DEFAULT_RCON_PORT))
    )
    if password is not None:
        resolved_pw = password
    elif "TF2_FORGE_RCON_PASSWORD" in os.environ:
        resolved_pw = os.environ["TF2_FORGE_RCON_PASSWORD"]
    elif state is not None:
        resolved_pw = state.rcon_password
    else:
        resolved_pw = ""
    return resolved_host, resolved_port, resolved_pw


def get_server_status(
    *,
    host: str | None = None,
    port: int | None = None,
    password: str | None = None,
    ds_dir: Path | None = None,
    timeout: float = 3.0,
    state_path: Path = DEFAULT_SERVER_STATE_PATH,
) -> DedicatedServerStatusResult:
    """Inspect dedicated server toolchain, managed process state, and live RCON status."""
    state = load_server_state(state_path)
    managed_running = state is not None and is_srcds_pid_running(state.pid)
    resolved_host, resolved_port, resolved_pw = resolve_rcon_target(
        host=host, port=port, password=password, state_path=state_path
    )
    steamcmd = find_steamcmd()
    resolved_ds = find_dedicated_server(ds_dir or (Path(state.ds_dir) if state and state.ds_dir else None))

    rcon_connected = False
    server_status: ServerStatus | None = None
    diagnostics: list[Diagnostic] = []

    should_query_rcon = managed_running or password is not None or host is not None or port is not None
    if should_query_rcon:
        try:
            with RCONClient(host=resolved_host, port=resolved_port, password=resolved_pw, timeout=timeout) as client:
                server_status = client.get_status()
            rcon_connected = True
        except RCONError as exc:
            diagnostics.append(
                Diagnostic(
                    code="RCON_UNREACHABLE",
                    severity="warning",
                    stage="server",
                    message=str(exc),
                )
            )

    return DedicatedServerStatusResult(
        ok=True,
        managed_running=managed_running,
        rcon_connected=rcon_connected,
        host=resolved_host,
        port=resolved_port,
        steamcmd_path=steamcmd,
        ds_dir=resolved_ds,
        state=state if managed_running else None,
        server_status=server_status,
        diagnostics=diagnostics,
    )
