"""Unit tests for TF2 camera capture math, console parsing, JPEG validation, and CLI."""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tf2_forge.cli import build_parser, main as cli_main
from tf2_forge.config import TF2Install
from tf2_forge.server.capture import (
    _ConsoleLogReader,
    _is_complete_jpeg,
    _send_hijack_cfg,
    capture_payload_surround,
    capture_realtime_video,
    capture_shot,
    capture_startmovie_video,
    compute_look_at_angles,
    extract_map_track_points,
    extract_marker_region,
    linear_flythrough_waypoints,
    orbit_waypoints,
    path_flythrough_waypoints,
    parse_cvar_value,
    parse_getpos_lines,
)


class TestCaptureHelpers(unittest.TestCase):
    def test_compute_look_at_angles_and_validation(self) -> None:
        # Looking +Y (north) and slightly down
        pitch, yaw, roll = compute_look_at_angles((0, -100, 100), (0, 0, 0))
        self.assertAlmostEqual(yaw, 90.0, places=2)
        self.assertAlmostEqual(pitch, 45.0, places=2)
        self.assertEqual(roll, 0.0)

        # Looking -X (west) and up
        pitch2, yaw2, _ = compute_look_at_angles((100, 0, 0), (0, 0, 100))
        self.assertAlmostEqual(yaw2, 180.0, places=2)
        self.assertAlmostEqual(pitch2, -45.0, places=2)

        with self.assertRaises(ValueError):
            compute_look_at_angles((10, 20, 30), (10, 20, 30))
        with self.assertRaises(ValueError):
            compute_look_at_angles((math.nan, 0, 0), (1, 0, 0))

    def test_waypoints_and_bounds(self) -> None:
        lin = linear_flythrough_waypoints((0, -100, 100), (0, 100, 100), (100, 0, 100), frames=5)
        self.assertEqual(len(lin), 5)
        self.assertEqual(lin[0].pos, (0.0, -100.0, 100.0))
        self.assertEqual(lin[-1].pos, (0.0, 100.0, 100.0))

        orb = orbit_waypoints((0, 0, 96), radius=500, height=300, frames=4)
        self.assertEqual(len(orb), 4)
        # 4 frames across 360 deg => 0, 90, 180, 270 deg (no duplicate start frame)
        self.assertAlmostEqual(orb[0].pos[0], 500.0, places=2)
        self.assertAlmostEqual(orb[1].pos[1], 500.0, places=2)
        self.assertAlmostEqual(orb[2].pos[0], -500.0, places=2)
        self.assertAlmostEqual(orb[3].pos[1], -500.0, places=2)

        with self.assertRaises(ValueError):
            orbit_waypoints((0, 0, 0), radius=-10, height=100, frames=10)
        with self.assertRaises(ValueError):
            orbit_waypoints((0, 0, 0), radius=100, height=100, frames=999)

        repo_root = Path(__file__).resolve().parent.parent
        pts = extract_map_track_points(repo_root / "maps" / "pl_frontier_odyssey.py")
        # 12 raw waypoints + pre-start flatbed node + smoothed Bezier corner arcs
        self.assertGreaterEqual(len(pts), 12)
        tour = path_flythrough_waypoints(pts, frames=20, offset_z=160.0)
        self.assertEqual(len(tour), 20)
        self.assertAlmostEqual(tour[0].pos[0], pts[0][0], places=1)

    def test_console_marker_region_getpos_and_cvar_parsing(self) -> None:
        lines = [
            'setpos 1 2 3;setang 4 5 6',  # stale line outside region
            '"cl_drawhud" = "0"',         # stale line outside region
            "BEGIN_TOK",
            '"cl_drawhud" = "1"',
            "setpos 100.5 -200.25 64.0;setang 12.5 90.0 0.0",
            "END_TOK",
        ]
        region = extract_marker_region(lines, "BEGIN_TOK", "END_TOK")
        self.assertIsNotNone(region)
        assert region is not None
        self.assertEqual(parse_cvar_value(region, "cl_drawhud"), "1")
        pose = parse_getpos_lines(region)
        self.assertIsNotNone(pose)
        assert pose is not None
        self.assertEqual(pose.pos, (100.5, -200.25, 64.0))
        self.assertEqual(pose.angles, (12.5, 90.0, 0.0))
        self.assertEqual(pose.source, "getpos")

    def test_jpeg_completion_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shot.jpg"
            p.write_bytes(b"\xff\xd8\xff\xe0truncated")
            self.assertFalse(_is_complete_jpeg(p))
            p.write_bytes(b"\xff\xd8\xff\xe0payload\xff\xd9")
            self.assertTrue(_is_complete_jpeg(p))

    def test_capture_restores_saved_original_cvar_not_hardcoded_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tf2_root = Path(tmp) / "TF2"
            (tf2_root / "tf" / "screenshots").mkdir(parents=True)
            (tf2_root / "tf" / "cfg").mkdir(parents=True)
            (tf2_root / "tf_win64.exe").write_bytes(b"")
            (tf2_root / "tf" / "console.log").write_text("", encoding="utf-8")
            install = TF2Install(root=tf2_root)
            out_img = Path(tmp) / "out.jpg"

            def _fake_send(_install: TF2Install, cmds: list[str]) -> Path:
                for c in cmds:
                    if c.startswith("jpeg "):
                        base = c.split()[1]
                        (tf2_root / "tf" / "screenshots" / f"{base}.jpg").write_bytes(
                            b"\xff\xd8\xff\xe0ok\xff\xd9"
                        )
                p = tf2_root / "tf" / "cfg" / "fake.cfg"
                p.write_text("", encoding="ascii")
                return p

            with patch("tf2_forge.server.capture.is_tf2_running", return_value=True), patch(
                "tf2_forge.server.capture.tf2_hijack_lock", side_effect=lambda: contextlib.nullcontext()
            ), patch(
                "tf2_forge.server.capture._send_hijack_cfg", side_effect=_fake_send
            ), patch("tf2_forge.server.capture._query_cvar", return_value="0"), patch(
                "tf2_forge.server.capture._restore_cvar", return_value="restored"
            ) as mock_restore, patch("tf2_forge.server.capture._ConsoleLogReader.poll_region", return_value=[]):
                res = capture_shot(
                    install,
                    pos=(0, -300, 200),
                    look_at=(0, 0, 96),
                    out_path=out_img,
                    no_hud=True,
                    settle_seconds=0.01,
                    timeout=1.0,
                )
                self.assertTrue(res.ok)
                self.assertTrue(out_img.is_file())
                self.assertEqual(res.restoration_status, "restored")
                mock_restore.assert_called_once_with(install, "cl_drawhud", "0")

    def test_cli_negative_coords_and_not_running_json(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["capture", "shot", "--pos", "-500", "-300", "250", "--look-at", "0", "-50", "96", "--json"]
        )
        self.assertEqual(args.pos, [-500.0, -300.0, 250.0])
        self.assertEqual(args.look_at, [0.0, -50.0, 96.0])

        with tempfile.TemporaryDirectory() as tmp:
            tf2_root = Path(tmp) / "TF2"
            (tf2_root / "tf").mkdir(parents=True)
            with patch("tf2_forge.server.capture.is_tf2_running", return_value=False):
                buf = StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(["--tf2-dir", str(tf2_root), "capture", "current", "--json"])
                self.assertEqual(rc, 1)
                payload = json.loads(buf.getvalue())
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["diagnostics"][0]["code"], "TF2_NOT_RUNNING")

        # Verify new 60 FPS video CLI flags parse cleanly including negative coordinates
        v_args = parser.parse_args(
            [
                "capture",
                "video",
                "--mode",
                "realtime",
                "--duration",
                "6",
                "--fps",
                "60",
                "--pos",
                "-400",
                "-900",
                "220",
                "--look-at",
                "-100",
                "-640",
                "128",
                "--drive-cart",
                "3",
                "--json",
            ]
        )
        self.assertEqual(v_args.mode, "realtime")
        self.assertEqual(v_args.duration, 6.0)
        self.assertEqual(v_args.fps, 60)
        self.assertEqual(v_args.drive_cart, 3)
        self.assertEqual(v_args.pos, [-400.0, -900.0, 220.0])

    def test_realtime_video_two_stage_spectator_and_cart_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tf2_root = Path(tmp) / "TF2"
            (tf2_root / "tf" / "cfg").mkdir(parents=True)
            (tf2_root / "tf_win64.exe").write_bytes(b"")
            install = TF2Install(root=tf2_root)
            out_mp4 = Path(tmp) / "realtime.mp4"
            sent: list[list[str]] = []

            def _fake_send(_install: TF2Install, cmds: list[str]) -> Path:
                sent.append(list(cmds))
                p = tf2_root / "tf" / "cfg" / f"fake_{len(sent)}.cfg"
                p.write_text("", encoding="ascii")
                return p

            class _FakeProc:
                returncode = 0
                stdout = ""
                stderr = ""

            def _fake_run(cmd: list[str], **_kwargs: object) -> _FakeProc:
                Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
                return _FakeProc()

            with patch("tf2_forge.server.capture.is_tf2_running", return_value=True), patch(
                "tf2_forge.server.capture.shutil.which", return_value="ffmpeg"
            ), patch(
                "tf2_forge.server.capture.tf2_hijack_lock", side_effect=lambda: contextlib.nullcontext()
            ), patch("tf2_forge.server.capture._send_hijack_cfg", side_effect=_fake_send), patch(
                "tf2_forge.server.capture.subprocess.run", side_effect=_fake_run
            ):
                res = capture_realtime_video(
                    install,
                    duration=2.0,
                    fps=60,
                    pos=(-400, -900, 220),
                    look_at=(0, -640, 128),
                    drive_cart=3,
                    out_path=out_mp4,
                    settle_spectator=0.01,
                    settle_pose=0.01,
                )

            self.assertTrue(res.ok)
            self.assertEqual(res.mode, "realtime")
            self.assertEqual(res.output_fps, 60)
            self.assertTrue(out_mp4.is_file())
            # Stage 1 spectator separate from Stage 2 setpos, cart driven then stopped in finally
            self.assertIn("jointeam spectator", sent[0])
            self.assertTrue(any(c.startswith("setpos ") for c in sent[1]))
            self.assertIn("ent_fire pl_train_case InValue 3", sent[2])
            self.assertIn("ent_fire pl_train_case InValue 0", sent[-1])

    def test_startmovie_video_restores_host_framerate_and_cleans_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tf2_root = Path(tmp) / "TF2"
            (tf2_root / "tf" / "cfg").mkdir(parents=True)
            (tf2_root / "tf_win64.exe").write_bytes(b"")
            install = TF2Install(root=tf2_root)
            out_mp4 = Path(tmp) / "startmovie.mp4"
            sent: list[list[str]] = []

            def _fake_send(_install: TF2Install, cmds: list[str]) -> Path:
                sent.append(list(cmds))
                for c in cmds:
                    if c.startswith("startmovie "):
                        prefix = c.split()[1]
                        for i in range(6):
                            (tf2_root / "tf" / f"{prefix}{i:04d}.jpg").write_bytes(
                                b"\xff\xd8\xff\xe0frame\xff\xd9"
                            )
                p = tf2_root / "tf" / "cfg" / f"fake_{len(sent)}.cfg"
                p.write_text("", encoding="ascii")
                return p

            class _FakeProc:
                returncode = 0
                stdout = ""
                stderr = ""

            def _fake_run(cmd: list[str], **_kwargs: object) -> _FakeProc:
                Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
                return _FakeProc()

            with patch("tf2_forge.server.capture.is_tf2_running", return_value=True), patch(
                "tf2_forge.server.capture.shutil.which", return_value="ffmpeg"
            ), patch(
                "tf2_forge.server.capture.tf2_hijack_lock", side_effect=lambda: contextlib.nullcontext()
            ), patch("tf2_forge.server.capture._query_cvar", return_value="0"), patch(
                "tf2_forge.server.capture._send_hijack_cfg", side_effect=_fake_send
            ), patch("tf2_forge.server.capture.subprocess.run", side_effect=_fake_run):
                res = capture_startmovie_video(
                    install,
                    duration=1.0,
                    fps=5,
                    drive_cart=2,
                    out_path=out_mp4,
                    wall_timeout=2.0,
                    settle_spectator=0.01,
                    settle_pose=0.01,
                )

            self.assertTrue(res.ok)
            self.assertEqual(res.mode, "startmovie")
            self.assertEqual(res.frame_count, 5)
            self.assertEqual(res.output_fps, 5)
            self.assertTrue(out_mp4.is_file())
            self.assertTrue(any("host_framerate 5" in c for c in sent))
            self.assertTrue(any("endmovie" in c and "host_framerate 0" in c for c in sent))
            # Owned startmovie JPEGs in tf/ were cleaned up
            self.assertEqual(list((tf2_root / "tf").glob("tf2_forge_sm_*.jpg")), [])

            # If ffmpeg times out after frames are staged, non-empty scratch_dir must be retained
            out_timeout = Path(tmp) / "timeout.mp4"
            with contextlib.chdir(tmp), patch("tf2_forge.server.capture.is_tf2_running", return_value=True), patch(
                "tf2_forge.server.capture.shutil.which", return_value="ffmpeg"
            ), patch(
                "tf2_forge.server.capture.tf2_hijack_lock", side_effect=lambda: contextlib.nullcontext()
            ), patch("tf2_forge.server.capture._query_cvar", return_value="0"), patch(
                "tf2_forge.server.capture._send_hijack_cfg", side_effect=_fake_send
            ), patch(
                "tf2_forge.server.capture.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="ffmpeg", timeout=180),
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    capture_startmovie_video(
                        install,
                        duration=1.0,
                        fps=5,
                        out_path=out_timeout,
                        wall_timeout=2.0,
                        settle_spectator=0.01,
                        settle_pose=0.01,
                    )
            retained = list((Path(tmp) / "build" / "captures").glob("_sm_*"))
            self.assertEqual(len(retained), 1)
            self.assertEqual(len(list(retained[0].glob("frame_*.jpg"))), 5)

    def test_payload_run_director_stations_and_cli_parsing(self) -> None:
        from tf2_forge.bsp import BSPPayloadCheckpoint, BSPPayloadInfo
        from tf2_forge.server.capture import plan_director_cameras

        info = BSPPayloadInfo(
            map_name="pl_test",
            bsp_path=Path("pl_test.bsp"),
            watcher_name="pl_watcher",
            train_name="pl_train",
            flatbed_name="pl_flatbed",
            ride_entity_name="pl_flatbed",
            ride_origin=(0.0, 0.0, 16.0),
            start_node="p1",
            goal_node="p4",
            timer_name="t1",
            setup_length=0,
            path_points=[(0.0, 0.0, 0.0), (1000.0, 0.0, 0.0), (2000.0, 0.0, 128.0), (3000.0, 0.0, 128.0)],
            checkpoints=[BSPPayloadCheckpoint(1, "cp1", "p4", 3, (3000.0, 0.0, 128.0))],
            total_track_length=3008.2,
        )
        stations = plan_director_cameras(info)
        self.assertGreaterEqual(len(stations), 4)
        self.assertAlmostEqual(stations[0].start_dist, 0.0)
        self.assertAlmostEqual(stations[-1].end_dist, info.total_track_length, places=0)

        parser = build_parser()
        args = parser.parse_args(
            [
                "capture",
                "payload-run",
                "pl_frontier_final",
                "--camera",
                "surround",
                "--views",
                "forward,left,right,back",
                "--timescale",
                "4",
                "--json",
            ]
        )
        self.assertEqual(args.target, "pl_frontier_final")
        self.assertEqual(args.camera, "surround")
        self.assertEqual(args.timescale, 4.0)
        self.assertIsNone(args.cam_height)

        p_args = parser.parse_args(["player", "test-spawn", "blu", "--duration", "2.5", "--json"])
        self.assertEqual(p_args.team, "blu")
        self.assertEqual(p_args.duration, 2.5)
        w_args = parser.parse_args(["player", "walk", "--to", "-500", "100", "160", "--to", "0", "200", "160"])
        self.assertEqual(w_args.to, [[-500.0, 100.0, 160.0], [0.0, 200.0, 160.0]])

    def test_player_join_waits_out_unassigned_pose_and_hides_team_class_panels(self) -> None:
        from tf2_forge.server.capture import CameraPose
        from tf2_forge.server.controller import player_join

        with tempfile.TemporaryDirectory() as tmp:
            tf_dir = Path(tmp) / "tf"
            (tf_dir / "cfg").mkdir(parents=True)
            (tf_dir / "console.log").write_text("", encoding="utf-8")
            install = TF2Install(root=Path(tmp))

            sent_cmds: list[list[str]] = []
            pose_seq = [
                CameraPose(pos=(0.0, 0.0, -355.0), angles=(0.0, 0.0, 0.0)),  # before_pose
                CameraPose(pos=(0.0, 0.0, -355.0), angles=(0.0, 0.0, 0.0)),  # poll 1: still loading
                CameraPose(pos=(-2976.0, -1968.0, 67.0), angles=(0.0, 0.0, 0.0)),  # spawned
            ]
            pose_idx = [0]

            def fake_get_pose(*_a: object, **_kw: object) -> CameraPose:
                p = pose_seq[min(pose_idx[0], len(pose_seq) - 1)]
                pose_idx[0] += 1
                return p
            fake_clock = [0.0]

            def fake_sleep(dt: float) -> None:
                fake_clock[0] += dt

            def fake_send(_inst: TF2Install, cmds: list[str]) -> Path:
                sent_cmds.append(list(cmds))
                return tf_dir / "cfg" / "noop.cfg"

            with (
                patch("tf2_forge.server.controller.is_tf2_running", return_value=True),
                patch("tf2_forge.server.controller._send_hijack_cfg", side_effect=fake_send),
                patch("tf2_forge.server.controller.get_player_pose", side_effect=fake_get_pose),
                patch("tf2_forge.server.controller.time.sleep", side_effect=fake_sleep),
                patch("tf2_forge.server.controller.time.monotonic", side_effect=lambda: fake_clock[0]),
            ):
                res = player_join(install, team="blu", player_class="scout", settle_seconds=1.5)

            self.assertTrue(res.ok)
            self.assertIsNotNone(res.end_pose)
            assert res.end_pose is not None
            self.assertEqual(res.end_pose.pos, (-2976.0, -1968.0, 67.0))
            flat = [c for batch in sent_cmds for c in batch]
            self.assertIn("hidepanel class_blue", flat)
            self.assertIn("hidepanel class_red", flat)
            self.assertIn("joinclass scout", flat)

    def test_player_walk_requires_vertical_proximity_for_arrival(self) -> None:
        from tf2_forge.server.capture import CameraPose
        from tf2_forge.server.controller import player_walk_to

        with tempfile.TemporaryDirectory() as tmp:
            tf_dir = Path(tmp) / "tf"
            (tf_dir / "cfg").mkdir(parents=True)
            install = TF2Install(root=Path(tmp))
            under_pose = CameraPose(pos=(100.0, 100.0, 64.0), angles=(0.0, 0.0, 0.0))

            with (
                patch("tf2_forge.server.controller.is_tf2_running", return_value=True),
                patch("tf2_forge.server.controller._send_hijack_cfg", return_value=tf_dir / "cfg" / "noop.cfg"),
                patch("tf2_forge.server.controller.get_player_pose", return_value=under_pose),
                patch("tf2_forge.server.controller.time.sleep", return_value=None),
            ):
                # Standing directly underneath an upper-floor waypoint must NOT succeed immediately
                res_upper = player_walk_to(install, [(100.0, 100.0, 512.0)], timeout=5.0)
                self.assertFalse(res_upper.ok)
                self.assertEqual(res_upper.waypoints_reached, 0)
                self.assertTrue(res_upper.stuck)

                # Same-floor arrival (eye Z=129 matching floor Z=64 within 64 HU eye offset) succeeds
                same_floor_pose = CameraPose(pos=(100.0, 100.0, 129.0), angles=(0.0, 0.0, 0.0))
                with patch("tf2_forge.server.controller.get_player_pose", return_value=same_floor_pose):
                    res_same = player_walk_to(install, [(100.0, 100.0, 64.0)], timeout=5.0)
                self.assertTrue(res_same.ok)
                self.assertEqual(res_same.waypoints_reached, 1)

    def test_payload_run_requires_verified_goal_capture_for_ok(self) -> None:
        from tf2_forge.bsp import BSPPayloadCheckpoint, BSPPayloadInfo
        from tf2_forge.server.capture import capture_payload_run

        with tempfile.TemporaryDirectory() as tmp:
            tf_dir = Path(tmp) / "tf"
            (tf_dir / "cfg").mkdir(parents=True)
            (tf_dir / "maps").mkdir(parents=True)
            (tf_dir / "console.log").write_text("", encoding="utf-8")
            install = TF2Install(root=Path(tmp))
            out_mp4 = Path(tmp) / "incomplete.mp4"

            info = BSPPayloadInfo(
                map_name="pl_test",
                bsp_path=tf_dir / "maps" / "pl_test.bsp",
                watcher_name="watcher",
                train_name="train",
                flatbed_name="flatbed",
                ride_entity_name="flatbed",
                ride_origin=(0.0, 0.0, 16.0),
                start_node="p0",
                goal_node="p1",
                timer_name="timer",
                setup_length=0,
                path_points=[(0.0, 0.0, 0.0), (1000.0, 0.0, 0.0)],
                checkpoints=[BSPPayloadCheckpoint(1, "pl_cp_1", "p1", 1, (1000.0, 0.0, 0.0))],
                total_track_length=1000.0,
            )

            class FakeProc:
                def __init__(self) -> None:
                    self.returncode: int | None = None
                    self.stdin = None

                def poll(self) -> int | None:
                    return self.returncode

                def wait(self, timeout: float | None = None) -> int:
                    self.returncode = 0
                    return 0

            def fake_popen(cmd: list[str], **_kw: object) -> FakeProc:
                Path(cmd[-1]).write_bytes(b"fake-mp4-data")
                return FakeProc()

            fake_clock = [0.0]

            def fake_sleep(dt: float) -> None:
                fake_clock[0] += dt

            # Cart stops 10 HU before goal (99% progress) without capturing final CP
            with (
                patch("tf2_forge.server.capture.sys.platform", "win32"),
                patch("tf2_forge.server.capture.shutil.which", return_value="ffmpeg"),
                patch("tf2_forge.server.capture.is_tf2_running", return_value=True),
                patch("tf2_forge.server.capture.extract_bsp_payload_info", return_value=info),
                patch("tf2_forge.server.capture._query_entity_origin", return_value=(990.0, 0.0, 0.0)),
                patch("tf2_forge.server.capture._query_payload_goal_captured", return_value=False) as mock_cap,
                patch("tf2_forge.server.capture._query_cvar", return_value="1"),
                patch("tf2_forge.server.capture._restore_cvar", return_value="restored"),
                patch("tf2_forge.server.capture._send_hijack_cfg", return_value=tf_dir / "cfg" / "noop.cfg"),
                patch("tf2_forge.server.capture.subprocess.Popen", side_effect=fake_popen),
                patch("tf2_forge.server.capture.time.sleep", side_effect=fake_sleep),
                patch("tf2_forge.server.capture.time.monotonic", side_effect=lambda: fake_clock[0]),
            ):
                res = capture_payload_run(
                    install,
                    "pl_test",
                    camera_mode="director",
                    reload_map=False,
                    max_duration=5.0,
                    out_path=out_mp4,
                )

            mock_cap.assert_called()
            self.assertFalse(res.ok)
            self.assertFalse(res.reached_goal)
            self.assertLess(res.progress_percent, 100.0)
            self.assertEqual(res.video_path, out_mp4.resolve())
            self.assertTrue(out_mp4.is_file())
            self.assertIn("PAYLOAD_RUN_INCOMPLETE", {d.code for d in res.diagnostics})

    def test_send_hijack_cfg_cleans_temp_file_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tf2_root = Path(tmp) / "TF2"
            (tf2_root / "tf" / "cfg").mkdir(parents=True)
            (tf2_root / "tf_win64.exe").write_bytes(b"")
            install = TF2Install(root=tf2_root)

            with patch(
                "tf2_forge.server.capture.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd=["tf_win64.exe"], timeout=20),
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    _send_hijack_cfg(install, ["echo hello"])

            self.assertEqual(list((tf2_root / "tf" / "cfg").glob("tf2_forge_cap_*.cfg")), [])

    def test_console_log_reader_poll_region_reads_lines_arriving_at_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "console.log"
            log_path.write_text("", encoding="utf-8")
            reader = _ConsoleLogReader(log_path)

            fake_clock = [0.0]

            def fake_sleep(dt: float) -> None:
                fake_clock[0] += dt
                # Lines arrive right as the final sleep crosses the deadline.
                log_path.write_text("BEGIN_M\nhello\nEND_M\n", encoding="utf-8")

            with (
                patch("tf2_forge.server.capture.time.monotonic", side_effect=lambda: fake_clock[0]),
                patch("tf2_forge.server.capture.time.sleep", side_effect=fake_sleep),
            ):
                region = reader.poll_region("BEGIN_M", "END_M", timeout=0.05)

            self.assertEqual(region, ["hello"])

    def test_payload_surround_validates_views_before_capturing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            install = TF2Install(root=Path(tmp))
            with patch("tf2_forge.server.capture.capture_payload_run") as mock_run:
                with self.assertRaises(ValueError):
                    capture_payload_surround(install, "pl_test", views=[])
                with self.assertRaises(ValueError):
                    capture_payload_surround(install, "pl_test", views=["forward", "bogus"])
                mock_run.assert_not_called()

    def test_player_move_releases_once_and_unlinks_cfgs_on_cleanup_error(self) -> None:
        from tf2_forge.server.capture import CameraPose
        from tf2_forge.server.controller import player_move

        with tempfile.TemporaryDirectory() as tmp:
            tf_dir = Path(tmp) / "tf"
            (tf_dir / "cfg").mkdir(parents=True)
            install = TF2Install(root=Path(tmp))
            sent: list[list[str]] = []

            def fake_send(_inst: TF2Install, cmds: list[str]) -> Path:
                sent.append(list(cmds))
                p = tf_dir / "cfg" / f"mv_{len(sent)}.cfg"
                p.write_text("", encoding="utf-8")
                return p

            pose_a = CameraPose(pos=(0.0, 0.0, 64.0), angles=(0.0, 0.0, 0.0))
            pose_b = CameraPose(pos=(200.0, 0.0, 64.0), angles=(0.0, 0.0, 0.0))
            with (
                patch("tf2_forge.server.controller.is_tf2_running", return_value=True),
                patch("tf2_forge.server.controller.tf2_hijack_lock", side_effect=lambda **_: contextlib.nullcontext()),
                patch("tf2_forge.server.controller._send_hijack_cfg", side_effect=fake_send),
                patch("tf2_forge.server.controller.get_player_pose", side_effect=[pose_a, pose_b]),
                patch("tf2_forge.server.controller.time.sleep", return_value=None),
            ):
                res = player_move(install, action="forward", duration=0.5)

            self.assertTrue(res.ok)
            # Exactly one move cfg + one release cfg (no duplicate release in finally)
            self.assertEqual(len(sent), 2)
            self.assertEqual(list((tf_dir / "cfg").glob("mv_*.cfg")), [])

            # If sleep raises and finally's release send fails, earlier cfg is still unlinked and original error propagates
            sent.clear()
            calls = [0]

            def failing_release(_inst: TF2Install, cmds: list[str]) -> Path:
                calls[0] += 1
                if calls[0] == 1:
                    p = tf_dir / "cfg" / "mv_held.cfg"
                    p.write_text("", encoding="utf-8")
                    return p
                raise OSError("hijack failed")

            with (
                patch("tf2_forge.server.controller.is_tf2_running", return_value=True),
                patch("tf2_forge.server.controller.tf2_hijack_lock", side_effect=lambda **_: contextlib.nullcontext()),
                patch("tf2_forge.server.controller._send_hijack_cfg", side_effect=failing_release),
                patch("tf2_forge.server.controller.get_player_pose", return_value=pose_a),
                patch("tf2_forge.server.controller.time.sleep", side_effect=RuntimeError("interrupted")),
            ):
                with self.assertRaises(RuntimeError):
                    player_move(install, action="forward", duration=0.5)

            self.assertEqual(list((tf_dir / "cfg").glob("mv_*.cfg")), [])

            # If the initial +forward hijack call times out, finally must still attempt key release
            sent.clear()

            def timeout_on_first(_inst: TF2Install, cmds: list[str]) -> Path:
                sent.append(list(cmds))
                if len(sent) == 1:
                    raise subprocess.TimeoutExpired(cmd="tf_win64.exe", timeout=15)
                p = tf_dir / "cfg" / "mv_rel.cfg"
                p.write_text("", encoding="utf-8")
                return p

            with (
                patch("tf2_forge.server.controller.is_tf2_running", return_value=True),
                patch("tf2_forge.server.controller.tf2_hijack_lock", side_effect=lambda **_: contextlib.nullcontext()),
                patch("tf2_forge.server.controller._send_hijack_cfg", side_effect=timeout_on_first),
                patch("tf2_forge.server.controller.get_player_pose", return_value=pose_a),
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    player_move(install, action="forward", duration=0.5)

            self.assertEqual(len(sent), 2)
            self.assertIn("-forward", sent[1])
            self.assertEqual(list((tf_dir / "cfg").glob("mv_*.cfg")), [])


if __name__ == "__main__":
    unittest.main()
