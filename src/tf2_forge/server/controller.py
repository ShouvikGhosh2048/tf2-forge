"""Live TF2 player movement controller for testing spawns, ramps, flanks, and navigation.

Uses official Source Engine input & team commands (`jointeam`, `joinclass`, `+forward`,
`+back`, `+moveleft`, `+moveright`, `+jump`, `+duck`, `setang`, `getpos`) delivered via
`-hijack` under the shared `tf2_hijack_lock()`. Always releases movement keys in `finally:`.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from tf2_forge.config import TF2Install
from tf2_forge.maps.validate import Diagnostic
from tf2_forge.maps.vmf import Vec3, _fmt_num
from tf2_forge.server.capture import (
    CameraPose,
    _ConsoleLogReader,
    _safe_unlink,
    _send_hijack_cfg,
    parse_getpos_lines,
    tf2_hijack_lock,
)
from tf2_forge.server.launcher import is_tf2_running

TEAM_COMMAND: dict[str, str] = {
    "blu": "blue",
    "blue": "blue",
    "red": "red",
    "spectator": "spectator",
    "spec": "spectator",
}

VALID_CLASSES: tuple[str, ...] = (
    "scout",
    "soldier",
    "pyro",
    "demoman",
    "heavy",
    "engineer",
    "medic",
    "sniper",
    "spy",
)

MOVE_COMMAND: dict[str, str | None] = {
    "forward": "forward",
    "back": "back",
    "left": "moveleft",
    "right": "moveright",
    "stay": None,
}

_RELEASE_ALL_KEYS = ["-forward", "-back", "-moveleft", "-moveright", "-jump", "-duck"]
_DISMISS_TEAM_CLASS_PANELS = [
    "gameui_hide",
    "hidepanel team",
    "hidepanel class",
    "hidepanel class_blue",
    "hidepanel class_red",
]


@dataclass(slots=True)
class PlayerActionResult:
    """Structured result for a single player join or timed movement action."""

    ok: bool
    action: str
    start_pose: CameraPose | None = None
    end_pose: CameraPose | None = None
    distance_moved_hu: float = 0.0
    horizontal_moved_hu: float = 0.0
    stuck: bool = False
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "start_pose": self.start_pose.to_dict() if self.start_pose else None,
            "end_pose": self.end_pose.to_dict() if self.end_pose else None,
            "distance_moved_hu": round(self.distance_moved_hu, 2),
            "horizontal_moved_hu": round(self.horizontal_moved_hu, 2),
            "stuck": self.stuck,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


@dataclass(slots=True)
class PlayerWalkResult:
    """Structured result for multi-waypoint walking or spawn-exit verification."""

    ok: bool
    mode: str  # "walk" | "test_spawn"
    start_pose: CameraPose | None = None
    end_pose: CameraPose | None = None
    waypoints_reached: int = 0
    waypoints_total: int = 0
    total_distance_hu: float = 0.0
    displacement_hu: float = 0.0
    stuck: bool = False
    elapsed_seconds: float = 0.0
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "start_pose": self.start_pose.to_dict() if self.start_pose else None,
            "end_pose": self.end_pose.to_dict() if self.end_pose else None,
            "waypoints_reached": self.waypoints_reached,
            "waypoints_total": self.waypoints_total,
            "total_distance_hu": round(self.total_distance_hu, 2),
            "displacement_hu": round(self.displacement_hu, 2),
            "stuck": self.stuck,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def _not_running_diag() -> Diagnostic:
    return Diagnostic(
        code="TF2_NOT_RUNNING",
        severity="error",
        stage="player",
        message="Team Fortress 2 is not currently running.",
        next_action="Launch TF2 first with `tf2-forge play <map>`.",
    )


def _dist3(a: Vec3, b: Vec3) -> float:
    return math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)


def get_player_pose(install: TF2Install, *, timeout: float = 2.5) -> CameraPose | None:
    """Query the local human player's live `(pos, angles)` via `getpos` in `tf/console.log`."""
    log_path = install.tf_dir / "console.log"
    if not log_path.is_file():
        return None
    reader = _ConsoleLogReader(log_path)
    tok = uuid.uuid4().hex[:8]
    begin_m = f"FORGE_POS_BEGIN_{tok}"
    end_m = f"FORGE_POS_END_{tok}"
    cfg = _send_hijack_cfg(install, [f"echo {begin_m}", "getpos", f"echo {end_m}"])
    try:
        region = reader.poll_region(begin_m, end_m, timeout=timeout)
        return parse_getpos_lines(region) if region is not None else None
    finally:
        _safe_unlink(cfg)


def _is_unassigned_pose(pose: CameraPose) -> bool:
    """Return True when `getpos` reports the unassigned origin fallback `(0, 0, <= -300)`."""
    x, y, z = pose.pos
    return abs(x) < 1.0 and abs(y) < 1.0 and z <= -300.0


def player_join(
    install: TF2Install,
    *,
    team: str = "blu",
    player_class: str = "scout",
    settle_seconds: float = 2.4,
) -> PlayerActionResult:
    """Join a TF2 team (`blu`, `red`, or `spectator`) and class, dismissing welcome menus."""
    team_key = team.strip().lower()
    if team_key not in TEAM_COMMAND:
        raise ValueError(f"Unsupported team {team!r}; expected blu, red, or spectator.")
    cls_key = player_class.strip().lower()
    if team_key not in ("spectator", "spec") and cls_key not in VALID_CLASSES:
        raise ValueError(f"Unsupported class {player_class!r}; expected one of {VALID_CLASSES}.")

    if not is_tf2_running():
        return PlayerActionResult(ok=False, action="join", diagnostics=[_not_running_diag()])

    cfgs: list[Path] = []
    with tf2_hijack_lock():
        try:
            before_pose = get_player_pose(install, timeout=1.0)
            # Stage 1: Switch team (opens class picker on the next tick when switching RED <-> BLU)
            stage1 = [
                "sv_cheats 1",
                "mp_disable_respawn_times 1",
                "mp_teams_unbalance_limit 0",
                "mp_autoteambalance 0",
                "cl_decline_first_notification",
                "gameui_hide",
                "closed_htmlpage",
                "hidepanel info",
                "hidepanel mapinfo",
                "hidepanel team",
                f"jointeam {TEAM_COMMAND[team_key]}",
            ]
            cfgs.append(_send_hijack_cfg(install, stage1))
            if TEAM_COMMAND[team_key] != "spectator":
                time.sleep(0.45)
                cfgs.append(
                    _send_hijack_cfg(
                        install,
                        [
                            "gameui_hide",
                            "hidepanel class",
                            "hidepanel class_blue",
                            "hidepanel class_red",
                            f"joinclass {cls_key}",
                        ],
                    )
                )
            # Poll until the player finishes loading/respawning rather than returning an unassigned
            # `(0, 0, -355)` pose or mid-deathcam ragdoll coordinates.
            wait_budget = max(0.5, float(settle_seconds))
            t0 = time.monotonic()
            deadline = t0 + wait_budget
            pose: CameraPose | None = None
            dismissed_late = False
            while True:
                time.sleep(0.25)
                elapsed = time.monotonic() - t0
                if not dismissed_late and elapsed >= 0.5:
                    cfgs.append(_send_hijack_cfg(install, list(_DISMISS_TEAM_CLASS_PANELS)))
                    dismissed_late = True
                pose = get_player_pose(install, timeout=1.2)
                if TEAM_COMMAND[team_key] == "spectator":
                    if pose is not None and elapsed >= min(1.0, wait_budget):
                        break
                elif pose is not None and not _is_unassigned_pose(pose):
                    moved_to_new_spawn = (
                        before_pose is None
                        or _is_unassigned_pose(before_pose)
                        or _dist3(before_pose.pos, pose.pos) >= 32.0
                    )
                    if (moved_to_new_spawn and elapsed >= 0.75) or elapsed >= min(1.8, wait_budget):
                        break
                if time.monotonic() >= deadline:
                    break
            if not dismissed_late:
                cfgs.append(_send_hijack_cfg(install, list(_DISMISS_TEAM_CLASS_PANELS)))
            ok = pose is not None and (TEAM_COMMAND[team_key] == "spectator" or not _is_unassigned_pose(pose))
            diags: list[Diagnostic] = []
            if not ok:
                diags.append(
                    Diagnostic(
                        code="POSE_UNAVAILABLE" if pose is None else "PLAYER_JOIN_FAILED",
                        severity="error",
                        stage="player",
                        message=(
                            "Could not read player position via `getpos` from console.log."
                            if pose is None
                            else f"Player remained unassigned at {pose.pos} after joining {team!r}."
                        ),
                        next_action="Ensure TF2 was launched with `-condebug` and is loaded into a map.",
                    )
                )
            return PlayerActionResult(
                ok=ok,
                action=f"join_{TEAM_COMMAND[team_key]}_{cls_key}",
                start_pose=pose,
                end_pose=pose,
                diagnostics=diags,
            )
        finally:
            for c in cfgs:
                _safe_unlink(c)


def player_move(
    install: TF2Install,
    *,
    action: str = "forward",
    duration: float = 1.5,
    yaw: float | None = None,
    pitch: float | None = None,
    jump: bool = False,
    duck: bool = False,
) -> PlayerActionResult:
    """Hold a real Source movement input (`+forward`/`+back`/`+moveleft`/`+moveright`) for `duration`s."""
    act = action.strip().lower()
    if act not in MOVE_COMMAND:
        raise ValueError(f"Unsupported move action {action!r}; expected one of {tuple(MOVE_COMMAND)}.")
    if not math.isfinite(duration) or duration <= 0.0 or duration > 30.0:
        raise ValueError(f"duration must be between 0 and 30 seconds, got {duration!r}.")
    if yaw is not None and not math.isfinite(yaw):
        raise ValueError(f"yaw must be finite, got {yaw!r}.")
    if pitch is not None and not math.isfinite(pitch):
        raise ValueError(f"pitch must be finite, got {pitch!r}.")

    if not is_tf2_running():
        return PlayerActionResult(ok=False, action=act, diagnostics=[_not_running_diag()])

    cfgs: list[Path] = []
    keys_held = False
    res = PlayerActionResult(ok=False, action=act)
    with tf2_hijack_lock():
        try:
            res.start_pose = get_player_pose(install)
            cmds = ["sv_cheats 1", "gameui_hide", "hidepanel info", "hidepanel mapinfo"]
            if yaw is not None or pitch is not None:
                p = 0.0 if pitch is None else float(pitch)
                y = (res.start_pose.angles[1] if res.start_pose else 0.0) if yaw is None else float(yaw)
                cmds.append(f"setang {_fmt_num(p)} {_fmt_num(y)} 0")
            move_cmd = MOVE_COMMAND[act]
            if move_cmd is not None:
                cmds.append(f"+{move_cmd}")
            if jump:
                cmds.append("+jump")
            if duck:
                cmds.append("+duck")

            has_held_input = (move_cmd is not None) or jump or duck
            if has_held_input:
                keys_held = True
            cfgs.append(_send_hijack_cfg(install, cmds))
            time.sleep(duration)
            if keys_held:
                cfgs.append(_send_hijack_cfg(install, list(_RELEASE_ALL_KEYS)))
                keys_held = False
            time.sleep(0.18)

            res.end_pose = get_player_pose(install)
            if res.start_pose and res.end_pose:
                res.distance_moved_hu = _dist3(res.start_pose.pos, res.end_pose.pos)
                res.horizontal_moved_hu = math.hypot(
                    res.end_pose.pos[0] - res.start_pose.pos[0],
                    res.end_pose.pos[1] - res.start_pose.pos[1],
                )
                res.stuck = act != "stay" and res.horizontal_moved_hu < 16.0
                res.ok = True
                if res.stuck:
                    res.diagnostics.append(
                        Diagnostic(
                            code="PLAYER_STUCK",
                            severity="warning",
                            stage="player",
                            message=(
                                f"Player moved only {res.horizontal_moved_hu:.1f} HU during {duration:.2f}s of "
                                f"`{act}` near {res.end_pose.pos}."
                            ),
                            next_action="Check for obstructing brush geometry, low headroom, or closed doors.",
                        )
                    )
            else:
                res.ok = True
            return res
        finally:
            if keys_held:
                try:
                    cfgs.append(_send_hijack_cfg(install, list(_RELEASE_ALL_KEYS)))
                except Exception:
                    pass
            for c in cfgs:
                _safe_unlink(c)


def player_walk_to(
    install: TF2Install,
    waypoints: Sequence[Vec3],
    *,
    step_seconds: float = 0.45,
    arrival_radius: float = 80.0,
    vertical_tolerance: float = 48.0,
    timeout: float = 25.0,
    auto_jump: bool = True,
) -> PlayerWalkResult:
    """Walk the live player sequentially through `(x, y, z)` waypoints using real `+forward` input."""
    if not waypoints:
        raise ValueError("waypoints must contain at least one (x, y, z) coordinate.")
    if not is_tf2_running():
        return PlayerWalkResult(
            ok=False,
            mode="walk",
            waypoints_total=len(waypoints),
            diagnostics=[_not_running_diag()],
        )

    cfgs: list[Path] = []
    keys_held = False
    res = PlayerWalkResult(ok=False, mode="walk", waypoints_total=len(waypoints))
    t0 = time.monotonic()

    with tf2_hijack_lock(timeout=30.0):
        try:
            cur_pose = get_player_pose(install)
            if cur_pose is None:
                res.diagnostics.append(
                    Diagnostic(
                        code="POSE_UNAVAILABLE",
                        severity="error",
                        stage="player",
                        message="Could not read live player position via `getpos` from console.log.",
                        next_action="Ensure TF2 was launched with `-condebug` and is loaded into a map.",
                    )
                )
                return res

            res.start_pose = cur_pose
            prev_pos = cur_pose.pos
            wp_idx = 0
            stuck_streak = 0

            while wp_idx < len(waypoints) and (time.monotonic() - t0) < timeout:
                target = waypoints[wp_idx]
                dx = target[0] - prev_pos[0]
                dy = target[1] - prev_pos[1]
                horiz_dist = math.hypot(dx, dy)
                # `getpos` reports eye Z (~64 HU above feet), while callers may pass either floor Z or eye Z.
                vert_dist = min(abs(target[2] - prev_pos[2]), abs(target[2] - (prev_pos[2] - 64.0)))
                if horiz_dist <= arrival_radius and vert_dist <= vertical_tolerance:
                    wp_idx += 1
                    res.waypoints_reached = wp_idx
                    stuck_streak = 0
                    continue

                yaw = math.degrees(math.atan2(dy, dx))
                step_cmds = [
                    "sv_cheats 1",
                    "gameui_hide",
                    f"setang 0 {_fmt_num(yaw)} 0",
                    "+forward",
                ]
                if auto_jump and stuck_streak >= 1:
                    step_cmds.append("+jump")
                keys_held = True
                step_cfg = _send_hijack_cfg(install, step_cmds)
                cfgs.append(step_cfg)
                time.sleep(min(step_seconds, max(0.15, horiz_dist / 360.0)))
                rel_cfg = _send_hijack_cfg(install, list(_RELEASE_ALL_KEYS))
                cfgs.append(rel_cfg)
                keys_held = False
                time.sleep(0.08)
                _safe_unlink(step_cfg)
                _safe_unlink(rel_cfg)

                next_pose = get_player_pose(install)
                if next_pose is None:
                    res.diagnostics.append(
                        Diagnostic(
                            code="POSE_UNAVAILABLE",
                            severity="error",
                            stage="player",
                            message="Lost live player position telemetry (`getpos`) mid-walk.",
                            next_action="Ensure TF2 remained loaded in-map with `-condebug` enabled.",
                        )
                    )
                    break
                step_moved = math.hypot(next_pose.pos[0] - prev_pos[0], next_pose.pos[1] - prev_pos[1])
                res.total_distance_hu += _dist3(prev_pos, next_pose.pos)
                prev_pos = next_pose.pos
                res.end_pose = next_pose

                if step_moved < 12.0:
                    stuck_streak += 1
                    if stuck_streak >= 3:
                        res.stuck = True
                        res.diagnostics.append(
                            Diagnostic(
                                code="PLAYER_STUCK",
                                severity="error",
                                stage="player",
                                message=(
                                    f"Player got stuck walking toward waypoint {wp_idx + 1} {target} "
                                    f"at {next_pose.pos}."
                                ),
                                next_action="Inspect blocking geometry or narrow doorway near that coordinate.",
                            )
                        )
                        break
                else:
                    stuck_streak = 0

            res.elapsed_seconds = time.monotonic() - t0
            if res.start_pose and res.end_pose:
                res.displacement_hu = math.hypot(
                    res.end_pose.pos[0] - res.start_pose.pos[0],
                    res.end_pose.pos[1] - res.start_pose.pos[1],
                )
            res.ok = (res.waypoints_reached == len(waypoints)) and not res.stuck
            return res
        finally:
            if keys_held:
                try:
                    cfgs.append(_send_hijack_cfg(install, list(_RELEASE_ALL_KEYS)))
                except Exception:
                    pass
            for c in cfgs:
                _safe_unlink(c)


def test_spawn_exit(
    install: TF2Install,
    *,
    team: str = "blu",
    player_class: str = "scout",
    walk_seconds: float = 2.0,
    min_move_hu: float = 180.0,
) -> PlayerWalkResult:
    """Join `team` and walk straight forward with real `+forward` input to prove the player can leave spawn."""
    t0 = time.monotonic()
    join_res = player_join(install, team=team, player_class=player_class, settle_seconds=1.3)
    if not join_res.ok or join_res.start_pose is None:
        return PlayerWalkResult(
            ok=False,
            mode="test_spawn",
            waypoints_total=1,
            elapsed_seconds=time.monotonic() - t0,
            diagnostics=join_res.diagnostics
            or [
                Diagnostic(
                    code="SPAWN_JOIN_FAILED",
                    severity="error",
                    stage="player",
                    message=f"Could not spawn on team {team!r} or read spawn pose.",
                )
            ],
        )

    move_res = player_move(install, action="forward", duration=walk_seconds, pitch=0.0)
    moved = move_res.horizontal_moved_hu
    passed = move_res.ok and moved >= min_move_hu and not move_res.stuck
    diags = list(move_res.diagnostics)
    if not passed and not any(d.code == "PLAYER_STUCK" for d in diags):
        diags.append(
            Diagnostic(
                code="SPAWN_EXIT_BLOCKED",
                severity="error",
                stage="player",
                message=(
                    f"Team {team!r} player only moved {moved:.1f} HU out of spawn "
                    f"(minimum required: {min_move_hu:.0f} HU); start={move_res.start_pose.pos if move_res.start_pose else None}, "
                    f"end={move_res.end_pose.pos if move_res.end_pose else None}."
                ),
                next_action="Check spawn room walls, cliff overlap, or func_respawnroomvisualizer alignment.",
            )
        )

    return PlayerWalkResult(
        ok=passed,
        mode="test_spawn",
        start_pose=move_res.start_pose,
        end_pose=move_res.end_pose,
        waypoints_reached=1 if passed else 0,
        waypoints_total=1,
        total_distance_hu=move_res.distance_moved_hu,
        displacement_hu=moved,
        stuck=not passed,
        elapsed_seconds=time.monotonic() - t0,
        diagnostics=diags,
    )
