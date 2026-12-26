"""Regression tests for the solo edit, compile, review and live evidence loop."""

import contextlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tf2_forge.audit.check import _cached, check
from tf2_forge.audit.evidence import digest, resolve_bsp, save_json
from tf2_forge.audit.production import visibility
from tf2_forge.config import TF2Install
from tf2_forge.maps.builder import load_map_script
from tf2_forge.maps.validate import validate_payload_round_spawns
from tf2_forge.server import smoke
from tf2_forge.server.launcher import launch_or_reload_map
from tf2_forge.studio_cli import brief

STUDIO = all(importlib.util.find_spec(dep) for dep in ("numpy", "scipy", "PIL", "moderngl"))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.install = TF2Install(self.root / "game")
        self.install.tf_dir.mkdir(parents=True)

    def test_single_author_skills_match_across_clients(self):
        root = Path(__file__).resolve().parents[1]

        def contents(client, name):
            base = root / client / "skills" / name
            return {f.relative_to(base).as_posix(): f.read_text(encoding="utf-8") for f in base.rglob("*.md")}

        for name in ("tf2-map-workflow", "tf2-payload-maps"):
            skill = contents(".agents", name)
            self.assertIn("SKILL.md", skill)
            self.assertEqual(skill, contents(".claude", name))

    def test_imports_are_isolated_and_same_second_edits_always_load(self):
        script = self.root / "pl_test.py"
        parts = self.root / "pl_test_parts"
        parts.mkdir()
        (parts / "__init__.py").write_text("from .yard import MATERIAL\n")
        module = parts / "yard.py"
        before = list(sys.meta_path)
        for color in ("red", "tan"):
            script.write_text(
                "from .pl_test_parts import MATERIAL\nfrom tf2_forge.maps.builder import MapBuilder\n"
                f"def build(): return MapBuilder(skyname=MATERIAL+'_{color}')\n"
            )
            module.write_text(f"MATERIAL = '{color}'\n")
            for path in (script, module):
                os.utime(path, (1000000000, 1000000000))
            self.assertEqual(load_map_script(script).skyname, f"{color}_{color}")
        module.write_text("raise ValueError('bad material')\n")
        with self.assertRaisesRegex(ValueError, "bad material"):
            load_map_script(script)
        self.assertEqual(before, sys.meta_path)
        self.assertFalse(any(k.startswith("tf2_forge_user_map_") for k in sys.modules))

    def test_source_cache_checks_real_inputs_and_failure_invalidates_latest(self):
        script = self.root / "pl_test.py"
        script.write_text("from tf2_forge.maps.builder import MapBuilder\ndef build(): return MapBuilder()\n")
        root = self.root / "checks"

        def run(**kwargs):
            return check(script, self.install, profile="source", root=root, **kwargs)

        with (
            patch("tf2_forge.audit.check.validate_vmf_structure", return_value=[]),
            patch("tf2_forge.audit.check.validate_vmf_assets", return_value=[]),
        ):
            first = run()
            self.assertTrue(first["ok"])
            self.assertTrue(run()["cached_check"])
            self.assertFalse(run(deep=True)["cached_check"])
            self.assertFalse(run(deep=True, fresh=True)["cached_check"])
            self.install.custom_dir.mkdir()
            (self.install.custom_dir / "material.vmt").write_text("new")
            self.assertFalse(run(deep=True)["cached_check"])
            script.write_text("raise RuntimeError('load failed')\n")
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                run()
            index = json.loads((root / script.stem / "source/latest.json").read_text())
            self.assertFalse(index["ok"])
            self.assertTrue(json.loads(Path(first["report"]).read_text())["ok"])

    def test_cached_build_needs_intact_logs_and_bsp(self):
        target = self.root / "test.bsp"
        record = self.root / "check.json"
        log = self.root / "vbsp.log"
        target.write_bytes(b"VBSP")
        log.write_text("OK")
        save_json(
            record,
            {
                "input": "key",
                "ok": True,
                "report": str(record),
                "bsp": str(target),
                "bsp_sha256": digest(target),
                "logs": [str(log)],
                "log_sha256": [digest(log)],
            },
        )
        self.assertIsNotNone(_cached(record, "key"))
        self.assertIsNone(_cached(record, "other"))
        self.assertEqual(resolve_bsp(str(record), self.install), target)
        log.write_text("error")
        self.assertIsNone(_cached(record, "key"))
        log.write_text("OK")
        target.write_bytes(b"VBSP modified")
        self.assertIsNone(_cached(record, "key"))
        with self.assertRaisesRegex(ValueError, "changed"):
            resolve_bsp(str(record), self.install)
        save_json(record, {"ok": False, "bsp": str(target)})
        with self.assertRaisesRegex(ValueError, "successful"):
            resolve_bsp(str(record), self.install)

    def test_mount_fingerprint_is_repeatable_between_processes(self):
        for mount in (self.install.tf_dir, self.install.hl2_dir):
            mount.mkdir(exist_ok=True)
            (mount / "pak_dir.vpk").write_bytes(b"index")
            (mount / "pak_000.vpk").write_bytes(b"volume")
        code = (
            "import sys; from pathlib import Path; sys.path[:0] = "
            + repr(sys.path)
            + "; from tf2_forge.config import TF2Install; from tf2_forge.audit.evidence import fingerprint; "
            "print(fingerprint(TF2Install(Path(sys.argv[1]))))"
        )

        def key(seed):
            return subprocess.check_output(
                [sys.executable, "-S", "-c", code, str(self.install.root)],
                env=dict(os.environ, PYTHONHASHSEED=str(seed)),
            )

        original = key(10)
        self.assertEqual(original, key(73))
        (self.install.tf_dir / "pak_000.vpk").write_bytes(b"changed volume")
        self.assertNotEqual(original, key(10))

    def test_measures_cluster_bits_and_rejects_bad_pvs(self):
        # A single byte covers two clusters. Padding bits above bit 1 do not count.
        data = struct.pack("<5iBBB", 2, 20, 0, 21, 0, 0xFF, 0, 1)
        self.assertEqual(visibility(data), {"clusters": 2, "mean_pct": 50.0, "p95_pct": 100.0})
        with self.assertRaisesRegex(ValueError, "Invalid PVS run"):
            visibility(data[:-1] + b"\0")

    def test_summary_cannot_bury_errors_under_repeated_warnings(self):
        warning = {"severity": "warning", "code": "W"}
        error = {"severity": "error", "code": "E"}
        data = {"findings": [warning] * 40 + [error], "report": "full.json"}
        out = brief(data)
        self.assertEqual(out["findings"], [error, warning])
        self.assertEqual(out["additional_findings"], 39)
        self.assertEqual(out["report"], data["report"])

    def test_named_round_bindings_are_independent_of_spawn_height_and_flags(self):
        entities = [("team_train_watcher", {}), ("team_control_point_round", {"targetname": "round_a"})]
        for team in (2, 3):
            entities.append(
                ("info_player_teamspawn", {"TeamNum": str(team), "spawnflags": "511", "origin": "100 100 16"})
            )
        self.assertEqual(len(validate_payload_round_spawns(entities)), 2)
        self.assertFalse(validate_payload_round_spawns(entities[:1] + entities[2:]))
        entities[2][1]["round_redspawn"] = "ROUND_A"
        entities[3][1]["round_bluespawn"] = "round_x"
        errors = validate_payload_round_spawns(entities)
        self.assertEqual(len(errors), 1)
        self.assertIn("BLU", errors[0].message)
        self.assertEqual(errors[0].severity, "error")
        entities[3][1]["controlpoint"] = "cp_a"
        self.assertEqual(validate_payload_round_spawns(entities)[0].severity, "warning")
        entities[3][1]["round_bluespawn"] = "round_a"
        self.assertFalse(validate_payload_round_spawns(entities))

    def test_fog_and_inspection_locations(self):
        from tf2_forge.audit.production import _nearby_labels
        from tf2_forge.maps.builder import MapBuilder

        m = MapBuilder()
        m.add_box((0, 0, 0), (16, 16, 32), "wood", label="pier")
        fog = m.add_fog(origin=(0, 0, 64), color=(100, 160, 210), start=800, end=3400, density=0.65)
        self.assertEqual(fog.properties["fogcolor"], "100 160 210")
        self.assertEqual(fog.properties["fogmaxdensity"], "0.65")
        self.assertEqual(_nearby_labels(m.vmf, (16, 8, 0)), ["pier"])
        self.assertFalse(_nearby_labels(m.vmf, (18, 8, 0)))
        with self.assertRaises(ValueError):
            m.add_fog(origin=(0, 0, 64), color=(100, 160, 210), start=900, end=900)

    def test_live_probe_never_overwrites_an_existing_map_or_cfg(self):
        bsp = self.root / "input.bsp"
        bsp.write_bytes(b"test")
        map_name = "pl_forge_probe_" + digest(bsp)[:16]
        self.install.maps_dir.mkdir()
        dest = self.install.maps_dir / (map_name + ".bsp")
        dest.write_bytes(b"unrelated")
        with (
            patch("tf2_forge.server.launcher.tf2_executable", return_value=self.root / "tf.exe"),
            patch("tf2_forge.server.launcher.is_tf2_running", return_value=False),
        ):
            with self.assertRaisesRegex(ValueError, "Refusing"):
                launch_or_reload_map(self.install, map_name, compiled_bsp=bsp, experiment_cfg=map_name + ".cfg")
            with self.assertRaisesRegex(ValueError, "Invalid"):
                launch_or_reload_map(self.install, "pl_badwater", compiled_bsp=bsp, experiment_cfg=map_name + ".cfg")
        self.assertEqual(dest.read_bytes(), b"unrelated")
        cfg = self.install.tf_dir / "cfg" / (map_name + ".cfg")
        cfg.parent.mkdir()
        cfg.write_text("preserve")
        info = SimpleNamespace(checkpoints=[SimpleNamespace(cp_name="cp")], ride_entity_name="cart", has_flatbed=False)
        with (
            patch.object(smoke, "extract_bsp_payload_info", return_value=info),
            patch.object(smoke, "expected_slots", return_value=[]),
            patch.object(smoke, "tf2_hijack_lock", return_value=contextlib.nullcontext()),
            patch.object(smoke, "launch_or_reload_map", side_effect=ValueError("launch failed")) as launch,
        ):
            with self.assertRaises(FileExistsError):
                smoke.smoke(bsp, self.install)
            self.assertEqual(cfg.read_text(), "preserve")
            launch.assert_not_called()
            cfg.unlink()
            with self.assertRaisesRegex(ValueError, "launch failed"):
                smoke.smoke(bsp, self.install)
            self.assertFalse(cfg.exists())
            self.assertFalse(list(self.install.tf_dir.rglob("*.nut")))

    def test_probe_cleanup_requires_the_exact_unnavigated_copy(self):
        self.install.maps_dir.mkdir()
        original = self.install.maps_dir / "pl_my_map.bsp"
        original.write_bytes(b"test")
        sha = digest(original)
        name = "pl_forge_probe_" + sha[:16]
        test = original.with_name(name + ".bsp")
        test.write_bytes(b"different")
        report = self.root / "run.json"
        for proposed in (original.stem, "../" + name, name):
            save_json(report, {"test_map": proposed, "bsp_sha256": sha, "mode": "spawns"})
            with self.assertRaises(ValueError):
                smoke.clean_probe(report, self.install)
        self.assertEqual(test.read_bytes(), b"different")
        test.write_bytes(original.read_bytes())
        for sidecar in (test.with_suffix(".nav"), self.install.tf_dir / "cfg" / (name + ".cfg")):
            sidecar.parent.mkdir(exist_ok=True)
            sidecar.touch()
            with self.assertRaises(ValueError):
                smoke.clean_probe(report, self.install)
            sidecar.unlink()
        self.assertTrue(smoke.clean_probe(report, self.install)["ok"])
        self.assertFalse(test.exists())
        self.assertEqual(original.read_bytes(), b"test")

    def test_round_requires_both_teams_at_every_handoff_and_reset(self):
        initial = {2: [("red", (100, 10, 16))], 3: [("blue", (-100, 10, 16))]}
        forward = {2: [("red2", (500, 10, 16))], 3: [("blue2", (200, 10, 16))]}
        events = [
            "START probe",
            "JOIN",
            "SPAWN 0 2 3 100 10 0 9 -,2=red",
            "SPAWN 0 3 6 -100 10 0 9 -,3=blue",
            "CAP 1",
            "SPAWN 1 2 3 500 10 0 33 -,2=red2",
            "SPAWN 1 3 6 200 10 0 33 -,3=blue2",
            "CAP 2",
            "RESET",
            "SPAWN 2 2 6 100 10 0 82 -,2=red",
            "SPAWN 2 3 3 -100 10 0 82 -,3=blue",
            "DONE",
        ]

        def run(lines):
            return smoke.evaluate(lines, [initial, forward], "round")

        self.assertTrue(run(events)["ok"])
        for i in range(2, len(events)):
            self.assertFalse(run(events[:i] + events[i + 1 :])["ok"], i)
        events[2] = "SPAWN 0 2 3 -100 10 0 9 -,3=blue"
        self.assertEqual({f["code"] for f in run(events)["findings"]}, {"LIVE_WRONG_ROOM", "LIVE_SPAWN_MISMATCH"})

    def test_bot_evidence_separates_living_in_spawn_from_finding_the_fight(self):
        events = ["CART 0 0 0 16", "BOT 3 5 0 0 0 1 -", "BOT 2 6 450 0 0 1 -,2=room", "CART 0 42 0 16", "DONE"]
        self.assertFalse(smoke.evaluate_bots(events, (100, 0, 0))["ok"])
        events.insert(-1, "BOT 2 6 120 0 0 2 -")
        result = smoke.evaluate_bots(events, (100, 0, 0))
        self.assertTrue(result["ok"])
        self.assertEqual(result["play"]["RED"]["closest_to_first_cp_hu"], 20.0)
        self.assertEqual(result["play"]["cart_displacement_hu"], 42.0)


@unittest.skipUnless(STUDIO, "Install .[studio] for offline render and simulation tests")
class ReviewTests(unittest.TestCase):
    def test_replay_preserves_source_pitch_and_near_avoids_sealed_space(self):
        from tf2_forge.studio.review import nearby_cameras, review_cameras

        scene = SimpleNamespace(solid=lambda v: v[0] < -0.01)
        views = nearby_cameras(scene, (0, 0, 0))
        self.assertEqual(len(views), 2)
        self.assertTrue(all(not scene.solid(view["pos"]) for view in views))
        self.assertEqual(review_cameras(scene, None, [], [], "custom", replay=views), views)
        with self.assertRaisesRegex(ValueError, "No empty camera"):
            nearby_cameras(SimpleNamespace(solid=lambda v: True), (0, 0, 0))

    def test_track_percent_uses_arc_length_and_pin_pitch_conversion(self):
        from tf2_forge.studio.review import review_cameras, track_cameras

        info = SimpleNamespace(path_points=[(0, 0, 16), (10, 0, 16), (400, 0, 16)], checkpoints=[])
        pins = [{"camera": {"pos": [1, 2, 3], "pitch": 12, "yaw": 30}}]
        cameras = review_cameras(None, info, pins, [], "custom", [50])
        self.assertEqual(cameras[1]["pos"], [200, 0, 68])
        self.assertEqual(cameras[0]["pitch"], -12)
        with self.assertRaises(ValueError):
            track_cameras(info, [-1])
        with self.assertRaises(ValueError):
            review_cameras(None, None, [], [(0, 0, float("nan"), 0, 0)], "custom")

    def test_sim_preserves_duplicate_io_uses_current_team_and_rejects_parent_cycle(self):
        from tf2_forge.studio.bsp import Ent, parse_entities
        from tf2_forge.studio.sim import Sim

        text = """
        {"classname" "logic_auto" "OnMapSpawn" "slot,SetTeam,2,0,-1" "OnMapSpawn" "slot,Enable,,0,-1"}
        {"classname" "info_player_teamspawn" "targetname" "slot" "TeamNum" "3" "StartDisabled" "1"}
        {"classname" "info_player_teamspawn" "targetname" "podium" "TeamNum" "3" "matchsummary" "1"}
        {"classname" "prop_dynamic" "targetname" "bad" "parentname" "bad"}
        """
        sim = Sim(SimpleNamespace(entities=lambda: [Ent(kv) for kv in parse_entities(text)], models=list))
        self.assertEqual([n.name for n in sim.active_spawns()["2"]], ["slot"])
        self.assertFalse(sim.active_spawns()["3"])
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            sim.matrix(sim.find("bad")[0])

    def test_spawn_slots_follow_control_point_ownership(self):
        from tf2_forge.studio.bsp import Ent, parse_entities
        from tf2_forge.studio.sim import Sim

        text = """
        {"classname" "team_control_point" "targetname" "cp_a" "point_default_owner" "2"}
        {"classname" "info_player_teamspawn" "TeamNum" "2" "controlpoint" "cp_a"}
        {"classname" "info_player_teamspawn" "TeamNum" "3" "controlpoint" "CP_A"}
        """
        sim = Sim(SimpleNamespace(entities=lambda: [Ent(kv) for kv in parse_entities(text)], models=list))
        self.assertEqual({t: len(slots) for t, slots in sim.active_spawns().items()}, {"2": 1, "3": 0})
        sim.input(sim.find("cp_a")[0], "setowner", "3")
        self.assertEqual({t: len(slots) for t, slots in sim.active_spawns().items()}, {"2": 0, "3": 1})

    def test_same_tick_close_cancels_pending_open(self):
        from tf2_forge.studio.bsp import Ent
        from tf2_forge.studio.sim import Sim

        gate = Ent([("classname", "func_movelinear"), ("targetname", "gate"), ("movedistance", "100")])
        sim = Sim(SimpleNamespace(entities=lambda: [gate], models=list))
        sim.push(0, "gate", "open")
        sim.push(0, "gate", "close")
        sim.run(2)
        self.assertEqual(sim.fraction(sim.find("gate")[0]), 0)

    def test_texture_paths(self):
        from tf2_forge.studio.vtf import tex_path

        self.assertEqual(tex_path(r"\models\X"), "materials/models/x.vtf")
        self.assertEqual(tex_path("materials/Test.vtf"), "materials/test.vtf")
