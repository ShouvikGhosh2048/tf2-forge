"""Instrument a disposable LAN listen server with one short-lived VScript.

Observe actual RED and BLU spawn locations before moving anyone. Round mode
then assists the push and witnesses a new spawn after each ownership change.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from pathlib import Path

from tf2_forge.audit.evidence import digest, save_json
from tf2_forge.bsp import extract_bsp_payload_info
from tf2_forge.config import TF2Install

from .capture import _ConsoleLogReader, tf2_hijack_lock
from .launcher import launch_or_reload_map


def clean_probe(report: Path, install: TF2Install) -> dict:
    """Retire one temporary probe copy. Keep navigated maps and every source artifact."""
    data = json.loads(report.read_text(encoding="utf-8"))
    sha = data.get("bsp_sha256")
    if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
        raise ValueError("Expected a smoke report with a BSP digest.")
    name = "pl_forge_probe_" + sha[:16]
    if data.get("test_map") != name or data.get("mode") not in ("spawns", "round", "bots"):
        raise ValueError("Expected a smoke report for the matching Forge test copy.")
    # Only ever derive the file name from the digest. Do not accept arbitrary
    # paths from the report or disturb a test with a NAV or a pending script.
    bsp = install.maps_dir / (name + ".bsp")
    with tf2_hijack_lock():
        if bsp.is_symlink() or bsp.resolve() != install.maps_dir.resolve() / bsp.name:
            raise ValueError("Refusing a linked test copy.")
        if bsp.with_suffix(".nav").exists() or (install.tf_dir / "cfg" / (name + ".cfg")).exists():
            raise ValueError("Keeping a probe with navigation or an active map config.")
        if not bsp.is_file() or digest(bsp) != sha:
            raise ValueError("Test copy missing or different from the smoke report.")
        bsp.unlink()
    return {"ok": True, "map": name, "test_map": name, "bsp_sha256": sha, "removed": str(bsp)}


def expected_slots(path, info):
    from tf2_forge.studio.bsp import BSP
    from tf2_forge.studio.sim import Sim

    bsp = BSP(path)
    expected = []
    for index in range(len(info.checkpoints)):
        sim = Sim(bsp)
        if index:
            sim.setup_over()
            mark = info.checkpoints[index - 1].path_node.lower()
            history = sim.ride(stop_after=mark)
            if not history or history[-1][1] != mark:
                raise ValueError(f"Could not predict spawns after {mark}")
            sim.run(sim.t + 1.5)
        targets = {int(team): [(n.name, n.e.origin) for n in nodes] for team, nodes in sim.active_spawns().items()}
        expected.append(targets)
    return expected


def evaluate(events, expected, mode):
    errors = []
    samples = []
    seen = set()
    caps = []
    stages = len(expected)
    reset = False

    def fail(code, message):
        errors.append({"code": code, "severity": "error", "message": message})

    for line in events:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "FAIL":
            fail("LIVE_PROBE_FAILED", line)
        elif parts[0] == "CAP":
            caps.append(int(parts[1]))
        elif parts[0] == "RESET":
            reset = True
        elif parts[0] == "SPAWN":
            if len(parts) != 9:
                fail("LIVE_BAD_SAMPLE", line)
                continue
            stage, team, player_class = map(int, parts[1:4])
            pos = tuple(map(float, parts[4:7]))
            stamp = float(parts[7])
            rooms = [room.split("=", 1) for room in parts[8].split(",") if "=" in room]
            if not 0 <= stage <= stages or team not in (2, 3) or not all(map(math.isfinite, (*pos, stamp))):
                fail("LIVE_BAD_SAMPLE", line)
                continue
            if stage != len(caps) or (stage == stages and not reset):
                fail("LIVE_STAGE", "Spawn arrived out of order")
            targets = expected[stage % stages]

            # Compare feet in XY with a separate vertical allowance for the drop
            # from a spawn entity onto the floor. Never accept a closer enemy slot.
            def distance(slot, pos=pos):
                _, (x, y, z) = slot
                return math.hypot(x - pos[0], y - pos[1], max(0, abs(z - pos[2]) - 20))

            own = min(targets[team], key=distance, default=None)
            other = min(map(distance, targets[5 - team]), default=math.inf)
            sample = {
                "stage": stage,
                "team": team,
                "player_class": player_class,
                "pos": pos,
                "game_time": stamp,
                "room_bounds": rooms,
                "nearest_expected": own[0] if own else None,
            }
            samples.append(sample)
            if rooms and not any(owner in ("0", str(team)) for owner, name in rooms):
                fail("LIVE_WRONG_ROOM", f"Team {team} at {pos} was only inside enemy room bounds {rooms}.")
            if not own or distance(own) > 36 or distance(own) >= other:
                fail(
                    "LIVE_SPAWN_MISMATCH",
                    f"Stage {stage} team {team} spawned at {pos} outside the predicted team slots.",
                )
            seen.add((stage, team))
    required = stages + 1 if mode == "round" else 1
    for i in range(required):
        for team in (2, 3):
            if (i, team) not in seen:
                fail("LIVE_NO_SAMPLE", f"Missing spawn for team {team} at stage {i}")
    if mode == "round" and (caps != list(range(1, stages + 1)) or not reset):
        fail("LIVE_ROUND_INCOMPLETE", "Need every checkpoint in order and a round reset.")
    if "DONE" not in events:
        fail("LIVE_INCOMPLETE", "No end marker. Check map readiness and VScript errors in the TF2 console.")
    return {"ok": not errors, "findings": errors, "samples": samples, "captures": caps, "reset": reset}


def evaluate_bots(events, objective):
    """Summarize observations. A bot near the point is not proof of a balanced fight."""
    paths = {2: {}, 3: {}}
    carts = []
    failures = []
    for line in events:
        tokens = line.split()
        if line.startswith("BOT ") and len(tokens) == 8:
            team, player = map(int, tokens[1:3])
            paths[team].setdefault(player, []).append((tuple(map(float, tokens[3:6])), tokens[7] == "-"))
        elif line.startswith("CART "):
            carts.append(tuple(map(float, tokens[2:5])))
        elif line.startswith("FAIL "):
            failures.append(line)
    if "DONE" not in events or len(carts) < 2:
        failures.append("Missing bot observation interval or cart samples.")
    play = {"cart_displacement_hu": round(math.dist(carts[0], carts[-1]), 1) if carts else None}
    for team, label in ((2, "RED"), (3, "BLU")):
        team_paths = list(paths[team].values())
        outside = [pos for series in team_paths for pos, clear in series if clear]
        movers = [max(math.dist(series[0][0], pos) for pos, clear in series) for series in team_paths]
        play[label] = {
            "bots_seen": len(team_paths),
            "seen_outside_rooms": sum(any(clear for pos, clear in s) for s in team_paths),
            "max_displacement_hu": round(max(movers, default=0), 1),
            "closest_to_first_cp_hu": round(min(math.dist(pos, objective) for pos in outside), 1) if outside else None,
        }
        if not outside:
            failures.append(f"No {label} bot observed outside respawn room bounds. Inspect setup, doors and NAV.")
    return {
        "ok": not failures,
        "play": play,
        "findings": [{"severity": "error", "code": "LIVE_BOT_OBSERVATION", "message": m} for m in failures],
    }


def smoke(path: Path, install: TF2Install, *, mode="spawns", timeout=180):
    if not 10 <= timeout <= 1800 or mode not in ("spawns", "round", "bots"):
        raise ValueError("Use spawns, round or bots with a 10–1800 second timeout")
    started = time.monotonic()
    info = extract_bsp_payload_info(path)
    if not info.checkpoints:
        raise ValueError("Need a linked Payload watcher with checkpoints")
    names = [cp.cp_name for cp in info.checkpoints]
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in [*names, info.ride_entity_name]):
        raise ValueError("Only simple alphanumeric entity names are supported in live tests.")
    expected = expected_slots(path, info) if mode != "bots" else []
    sha = digest(path)
    token = uuid.uuid4().hex[:16]
    test_map = "pl_forge_probe_" + sha[:16]
    extra = {}
    if mode == "bots":
        from .nav import generate_nav_mesh

        if timeout < 75:
            raise ValueError("Allow at least 75 seconds for the spawn, navigation and bot phases.")
        # Test the freshly selected map before any AI or navigation work. Reuse
        # its exact hash-specific NAV only if the standard verifier accepts it.
        first = smoke(path, install, mode="spawns", timeout=min(120, timeout - 50))
        if not first["ok"]:
            return dict(first, requested_mode="bots")
        if first["bsp_sha256"] != sha:
            raise ValueError("BSP changed during the spawn check")
        extra["spawn_report"] = first["report"]
        nav = generate_nav_mesh(
            install, test_map, reload_map=False, timeout=max(10, timeout - (time.monotonic() - started) - 50)
        )
        if not nav.ok or not nav.bsp_size_matches:
            raise ValueError("Bot observation requires a verified NAV. " + " ".join(d.message for d in nav.diagnostics))
        extra["navigation"] = nav.to_dict()
    prefix = "FORGE_" + token
    stem = "forge_probe_" + token
    cfg = install.tf_dir / "cfg" / (test_map + ".cfg")
    script = install.tf_dir / "scripts/vscripts" / (stem + ".nut")
    template = Path(__file__).with_name("probe.nut").read_text(encoding="ascii")
    for key, value in {
        "MAP": test_map,
        "PREFIX": prefix,
        "TRAIN": info.ride_entity_name,
        "POINTS": names,
        "ROUND": mode == "round",
        "BOTS": mode == "bots",
        "TIMEOUT": max(1, int(timeout - (time.monotonic() - started))),
        "HEIGHT": 54 if info.has_flatbed else 76,
    }.items():
        template = template.replace("@" + key + "@", json.dumps(value))
    events = []
    with tf2_hijack_lock():
        reader = _ConsoleLogReader(install.tf_dir / "console.log")
        cfg.parent.mkdir(parents=True, exist_ok=True)
        script.parent.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            for file, data in ((script, template), (cfg, f"sv_lan 1\nsv_cheats 1\nscript_execute {stem}\n")):
                with file.open("x", encoding="ascii") as stream:
                    created.append(file)
                    stream.write(data)
            result = launch_or_reload_map(install, test_map, compiled_bsp=path, experiment_cfg=cfg.name)
            if not result.ok or digest(result.installed_bsp_path) != sha:
                raise ValueError("Local probe differs from the requested BSP")
            while time.monotonic() - started < timeout:
                for line in reader.read_new_lines():
                    if prefix + " " in line:
                        events.append(line.partition(prefix + " ")[2].strip())
                    elif events and "EntSelectSpawnPoint(): No valid spawns" in line:
                        events.append("WARNING " + line.strip()[:180])
                if any(e == "DONE" or e.startswith("FAIL ") for e in events):
                    break
                time.sleep(0.25)
        finally:
            for file in reversed(created):
                file.unlink(missing_ok=True)
    if mode == "bots":
        report = evaluate_bots(events, info.path_points[info.checkpoints[0].path_index])
        report.update(extra)
    else:
        report = evaluate(events, expected, mode)
    if any(e.startswith("WARNING ") for e in events):
        report["ok"] = False
        report["findings"].append(
            {
                "code": "LIVE_SPAWN_FALLBACK",
                "severity": "error",
                "message": "TF2 could not select a valid spawn. See the class and team in the event log.",
            }
        )
    dest = Path("build/smoke").resolve() / path.stem / f"{token}.json"
    report.update(
        map=path.stem,
        mode=mode,
        test_map=test_map,
        bsp_sha256=sha,
        events=events,
        elapsed_seconds=round(time.monotonic() - started, 2),
        report=str(dest),
        limitations=[
            "Sampled player locations, not every class or slot. Expected groups are simulated.",
            "Assisted movement in round mode. Bot pathfinding, exits, resupply and balance need separate tests.",
        ],
    )
    if mode == "bots":
        report["limitations"] = [
            "40 seconds of bot free play with shortened setup. Positions are sampled once per second.",
            "Displacements can include respawns. Room bounds and distance to A are approximate.",
            "This does not prove that bots defended successfully or that a fight is balanced.",
        ]
    save_json(dest, report)
    return report
