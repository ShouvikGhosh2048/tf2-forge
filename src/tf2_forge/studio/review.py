"""Repeatable player-eye views for a candidate or a reference BSP."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tf2_forge.assets import AssetCatalog
from tf2_forge.audit.evidence import digest, fingerprint, save_json
from tf2_forge.bsp import extract_bsp_payload_info

from .files import GameFS
from .sim import Sim


def _camera(label, pos, pitch, yaw):
    values = [float(x) for x in (*pos, pitch, yaw)]
    if len(values) != 5 or not all(math.isfinite(x) for x in values):
        raise ValueError(f"Expected finite x y z pitch yaw for {label}")
    return {"label": label, "pos": values[:3], "pitch": values[3], "yaw": values[4]}


def track_cameras(info, percentages=(), include_points=True):
    """Sample by distance along the route so camera placement is independent of node density."""
    path = np.asarray(info.path_points)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

    def at(d):
        return np.array([np.interp(d, distance, col) for col in path.T])

    cameras = []
    for pct in percentages:
        if not 0 <= pct <= 100:
            raise ValueError("--at accepts track percentages from 0 to 100.")
        d = pct * distance[-1] / 100
        dx, dy, dz = at(d + 240) - at(d - 32)
        cameras.append(
            _camera(
                f"Track {pct:g}%",
                at(d) + [0, 0, 52],
                3 - math.degrees(math.atan2(dz, math.hypot(dx, dy))),
                math.degrees(math.atan2(dy, dx)),
            )
        )
    if not include_points:
        return cameras
    for cp in info.checkpoints:
        mark = distance[cp.path_index]
        for offset, name, sign in ((-576, "approach", 1), (-144, "contact", 1), (256, "reverse", -1)):
            d = float(np.clip(mark + offset, 0, distance[-1]))
            dest = float(np.clip(d + 480 * sign, 0, distance[-1]))
            if abs(dest - d) < 32:
                dest = mark
            dx, dy, dz = at(dest) - at(d)
            if abs(dx) + abs(dy) < 0.1:
                dx, dy, dz = at(d) - at(d - 128)
            # Forge emits path_track 16 HU above the railbed. Other maps vary.
            cameras.append(
                _camera(
                    f"CP {cp.ordinal}  {name}",
                    at(d) + [0, 0, 52],
                    3 - math.degrees(math.atan2(dz, math.hypot(dx, dy))),
                    math.degrees(math.atan2(dy, dx)),
                )
            )
    return cameras


def nearby_cameras(scene, target):
    """Look toward a finding from two open directions. These are inspection views."""
    center = np.asarray(target, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Use a finite --near X Y Z target.")
    choices = []
    for yaw in range(0, 360, 45):
        angle = math.radians(yaw)
        direction = np.array([math.cos(angle), math.sin(angle), -0.26])
        # Favor clear sightlines. The reported point may be inside the defect.
        for distance in (256, 128, 64):
            p = center - distance * direction
            if scene.solid(p):
                continue
            blocked = sum(scene.solid(p + (center - p) * t) for t in np.linspace(0.05, 0.9, 14))
            choices.append((blocked, -distance, yaw, p))
    cameras = []
    for blocked, _, yaw, p in sorted(choices):
        if cameras and abs((yaw - cameras[0]["yaw"] + 180) % 360 - 180) < 90:
            continue
        label = "Near " + " ".join(f"{value:g}" for value in center)
        cameras.append(_camera(label + ("  check occlusion" if blocked else ""), p, math.degrees(math.atan(0.26)), yaw))
        if len(cameras) == 2:
            break
    if not cameras:
        raise ValueError(f"No empty camera near {target}. Use --view from outside the solid.")
    return cameras


def review_cameras(scene, info, pins, extra, preset, percentages=(), near=(), replay=()):
    cameras = []
    for camera in replay:
        cameras.append(_camera(camera["label"], camera["pos"], camera["pitch"], camera["yaw"]))
    for target in near:
        cameras.extend(nearby_cameras(scene, target))
    for pin in pins:
        cam = pin.get("camera") or {}
        if cam.get("pos") is not None and "yaw" in cam and "pitch" in cam:
            cameras.append(_camera("Pin  " + pin.get("text", "")[:54], cam["pos"], -cam["pitch"], cam["yaw"]))
    for i, (x, y, z, pitch, yaw) in enumerate(extra):
        cameras.append(_camera(f"Custom {i + 1}", (x, y, z), pitch, yaw))
    if percentages and not info:
        raise ValueError("--at requires a linked Payload route.")
    if info:
        cameras.extend(track_cameras(info, percentages, preset != "custom"))
    if preset == "custom":
        if not cameras:
            raise ValueError("Custom cameras need --view, --near, --at, --replay or saved --pins.")
        return cameras
    if preset == "all" or not info:
        for e in scene.ents:
            if e.cls == "info_observer_point":
                pitch, yaw, _ = map(float, e.get("angles", "0 0 0").split())
                cameras.append(_camera("Observer  " + e.get("targetname", ""), e.origin, pitch, yaw))
        for team in ("3", "2"):
            groups = set()
            for e in scene.ents:
                if e.cls == "info_player_teamspawn" and e.get("teamnum") == team:
                    name = e.get("targetname", "")
                    if name in groups:
                        continue
                    groups.add(name)
                    yaw = float(e.get("angles", "0 0 0").split()[1])
                    cameras.append(
                        _camera(
                            ("BLU" if team == "3" else "RED") + " spawn  " + name,
                            np.array(e.origin) + [0, 0, 56],
                            0,
                            yaw,
                        )
                    )
    if not cameras:
        raise ValueError("No cameras found. Provide --view X Y Z PITCH YAW.")
    return cameras


def _plan(scene, info, root):
    """Orthographic overview with the route and a distance/height profile."""
    coords = np.array(info.path_points)
    center = (coords.max(axis=0) + coords.min(axis=0)) / 2
    w, h = scene.size
    span = max(np.ptp(coords[:, 0]) + 1152, (np.ptp(coords[:, 1]) + 1152) * w / h)
    scale = w / span
    plan = Image.new("RGB", (w * 2, h * 2 + 164), "#151b22")
    plan.paste(scene.ortho(*center[:2], span).resize((w * 2, h * 2), Image.Resampling.LANCZOS))
    draw = ImageDraw.Draw(plan)
    points = [(w + 2 * (p[0] - center[0]) * scale, h - 2 * (p[1] - center[1]) * scale) for p in coords]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    profile = [
        (
            32 + d / max(1, dist[-1]) * (2 * w - 64),
            h * 2 + 124 - (z - coords[:, 2].min()) / max(64, np.ptp(coords[:, 2])) * 78,
        )
        for d, z in zip(dist, coords[:, 2])
    ]
    font = ImageFont.load_default(size=16)
    for curve in (points, profile):
        draw.line(curve, "#18202a", 8)
        draw.line(curve, "#ffc14d", 4)
        for i, idx in enumerate([0] + [cp.path_index for cp in info.checkpoints]):
            x, y = curve[idx]
            draw.ellipse((x - 14, y - 14, x + 14, y + 14), fill="#ffcc60", outline="#18202a", width=2)
            draw.text((x, y), str(i) if i else "S", fill="#151b22", anchor="mm", font=font)
    draw.text(
        (16, h * 2 + 8),
        f"Track   {dist[-1]:,.0f} HU     Elevation   {coords[:, 2].min():.0f} to "
        f"{coords[:, 2].max():.0f} HU     North up",
        fill="white",
        font=font,
    )
    plan.save(root / "route.jpg", quality=90)


def render_review(
    path,
    install,
    *,
    root=Path("build/reviews"),
    pins=None,
    extra=(),
    percentages=(),
    near=(),
    replay=None,
    preset="route",
    after=0,
    fresh=False,
    include_custom=True,
    include_hl2=True,
):
    from .render import Scene

    notes = json.loads(pins.read_text(encoding="utf-8")) if pins else {}
    if notes.get("map_name", path.stem) != path.stem:
        raise ValueError("Those pin cameras belong to a different map.")
    previous = json.loads(replay.read_text(encoding="utf-8")) if replay else {}
    if replay and (previous.get("map") != path.stem or not previous.get("cameras")):
        raise ValueError("--replay requires a review.json for the same map.")
    fixed = [{k: c[k] for k in ("label", "pos", "pitch", "yaw")} for c in previous.get("cameras", [])]
    if fixed:
        preset = "custom"
    sha = digest(path)
    params = [
        sha,
        fingerprint(install),
        preset,
        after,
        notes,
        extra,
        percentages,
        near,
        fixed,
        include_custom,
        include_hl2,
    ]
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]
    root = root.resolve() / path.stem / key
    record = root / "review.json"
    if not fresh and record.is_file():
        existing = json.loads(record.read_text(encoding="utf-8"))
        if all(Path(p).is_file() for p in existing["files"]):
            return dict(existing, cached=True)
    root.mkdir(parents=True, exist_ok=True)
    record.unlink(missing_ok=True)
    try:
        info = extract_bsp_payload_info(path)
    except ValueError:
        info = None
    if after and (not info or not 1 <= after <= len(info.checkpoints)):
        raise ValueError("--after needs an existing checkpoint ordinal.")
    fs = GameFS(AssetCatalog.from_install(install, include_custom=include_custom, include_hl2=include_hl2))
    scene = Scene(path, size=(768, 432), fs=fs, maxtex=256)
    try:
        cameras = review_cameras(scene, info, notes.get("pins", []), extra, preset, percentages, near, fixed)
        if len(cameras) > 96:
            raise ValueError("Review at most 96 views at a time.")
        limitations = [
            "Offline approximation. Verify materials, animated poses, occlusion, effects and exposure in game.",
            "Route cameras are approximate. Use --view or a pin to inspect holds away from the track.",
        ]
        if not scene.bsp.lump("LIGHTING") and not scene.bsp.lump("LIGHTING_HDR"):
            limitations.append("Unlit draft. Do not judge lighting.")
        if after:
            scene.sim = Sim(scene.bsp)
            scene.sim.setup_over()
            goal = info.checkpoints[after - 1].path_node.lower()
            visits = scene.sim.ride(stop_after=goal)
            if not visits or visits[-1][1] != goal:
                raise ValueError(f"Simulation could not reach checkpoint {after}")
            scene.sim.run(scene.sim.t + 10)
            limitations.append(
                "Estimated mover poses 10s after path node. Some I/O, AI and round transitions are not simulated."
            )
            limitations.extend(scene.sim.problems[:8])
        files = []
        if info and preset != "custom":
            _plan(scene, info, root)
            files.append(str(root / "route.jpg"))
        sheets = []
        w, h = scene.size
        font = ImageFont.load_default(size=17)
        for i, cam in enumerate(cameras):
            if i % 6 == 0:
                sheet = Image.new("RGB", (2 * w, math.ceil(min(6, len(cameras) - i) / 2) * (h + 34)), "#141b24")
                draw = ImageDraw.Draw(sheet)
            x, y = i % 2 * w, i % 6 // 2 * (h + 34)
            cam["in_solid"] = scene.solid(np.asarray(cam["pos"]))
            view = scene.shoot(cam["pos"], cam["pitch"], cam["yaw"], 90)
            rgb = np.asarray(view)
            cam["white_pct"] = round(100 * float(np.all(rgb >= 250, axis=2).mean()), 2)
            cam["black_pct"] = round(100 * float(np.all(rgb <= 5, axis=2).mean()), 2)
            sheet.paste(view, (x, y + 34))
            draw.text(
                (x + 12, y + 7),
                cam["label"] + ("   IN SOLID" if cam["in_solid"] else ""),
                fill="#ffcd72" if cam["in_solid"] else "white",
                font=font,
            )
            if i % 6 == 5 or i == len(cameras) - 1:
                file = root / f"views-{i // 6 + 1:02d}.jpg"
                sheet.save(file, quality=92)
                sheets.append(str(file))
        result = {
            "ok": True,
            "map": path.stem,
            "cached": False,
            "bsp_sha256": sha,
            "after_cp": after,
            "files": sheets + files,
            "cameras": cameras,
            "report": str(record),
            "asset_errors": scene.load_errors,
            "limitations": limitations,
        }
        save_json(record, result)
        return result
    finally:
        if scene.fs.z:
            scene.fs.z.close()
        scene.ctx.release()
