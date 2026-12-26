"""Unit and integration tests for compiled BSP Payload auditing (`audit_compiled`) and `studio.walk`."""

from __future__ import annotations

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_HAS_STUDIO_DEPS = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("scipy") is not None

if _HAS_STUDIO_DEPS:
    from tf2_forge.audit.compiled import audit_compiled
    from tf2_forge.studio.bsp import LUMP


# ---------------------------------------------------------------------------
# Minimal valid VBSP v20 synthesizer for deterministic unit/control tests
# ---------------------------------------------------------------------------
def _pack_box_brushes(
    model_boxes: list[list[tuple[tuple[float, float, float], tuple[float, float, float], int]]],
) -> dict[int, bytes]:
    """Pack world + entity AABB brush models into valid VBSP PLANES/BRUSHES/BRUSHSIDES/LEAFS/LEAFBRUSHES/MODELS lumps."""
    planes = bytearray()
    brushes = bytearray()
    brushsides = bytearray()
    leafs = bytearray()
    leafbrushes = bytearray()
    models = bytearray()

    plane_idx = 0
    brush_idx = 0
    side_idx = 0
    lb_idx = 0

    for leaf_idx, boxes in enumerate(model_boxes):
        first_lb = lb_idx
        if boxes:
            m_mins = [min(b[0][k] for b in boxes) for k in range(3)]
            m_maxs = [max(b[1][k] for b in boxes) for k in range(3)]
        else:
            m_mins = [0.0, 0.0, 0.0]
            m_maxs = [0.0, 0.0, 0.0]

        for lo, hi, contents in boxes:
            first_side = side_idx
            # 6 axis-aligned outward planes: +x, -x, +y, -y, +z, -z
            six = (
                (1.0, 0.0, 0.0, float(hi[0]), 0),
                (-1.0, 0.0, 0.0, -float(lo[0]), 0),
                (0.0, 1.0, 0.0, float(hi[1]), 1),
                (0.0, -1.0, 0.0, -float(lo[1]), 1),
                (0.0, 0.0, 1.0, float(hi[2]), 2),
                (0.0, 0.0, -1.0, -float(lo[2]), 2),
            )
            for nx, ny, nz, dist, ptype in six:
                planes.extend(struct.pack("<3ffi", nx, ny, nz, dist, ptype))
                brushsides.extend(struct.pack("<Hhhh", plane_idx, 0, -1, 0))
                plane_idx += 1
                side_idx += 1
            brushes.extend(struct.pack("<iii", first_side, 6, contents))
            leafbrushes.extend(struct.pack("<H", brush_idx))
            brush_idx += 1
            lb_idx += 1

        num_lb = lb_idx - first_lb
        # Leaf version 1 format (32 bytes): contents(i4), cluster(i2), areaflags(i2), mins(3i2), maxs(3i2),
        # firstleafface(u2), numleaffaces(u2), firstleafbrush(u2), numleafbrushes(u2), waterdata(i2), pad(i2)
        leafs.extend(
            struct.pack(
                "<ihh3h3hHHHHhh",
                0,
                0,
                0,
                int(m_mins[0]),
                int(m_mins[1]),
                int(m_mins[2]),
                int(m_maxs[0]),
                int(m_maxs[1]),
                int(m_maxs[2]),
                0,
                0,
                first_lb,
                num_lb,
                -1,
                0,
            )
        )
        # Model (48 bytes): mins(3f), maxs(3f), origin(3f), headnode(i4), firstface(i4), numfaces(i4)
        # Negative headnode = -1 - leaf_idx points directly to that leaf in Brushes.of_model().
        models.extend(
            struct.pack(
                "<3f3f3fiii",
                *m_mins,
                *m_maxs,
                0.0,
                0.0,
                0.0,
                -1 - leaf_idx,
                0,
                0,
            )
        )

    return {
        LUMP["PLANES"]: bytes(planes),
        LUMP["BRUSHES"]: bytes(brushes),
        LUMP["BRUSHSIDES"]: bytes(brushsides),
        LUMP["LEAFS"]: bytes(leafs),
        LUMP["LEAFBRUSHES"]: bytes(leafbrushes),
        LUMP["MODELS"]: bytes(models),
    }


def _entities_to_text(entities: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for ent in entities:
        lines = ["{"]
        for k, v in ent.items():
            if isinstance(v, list):
                for item in v:
                    lines.append(f'"{k}" "{item}"')
            else:
                lines.append(f'"{k}" "{v}"')
        lines.append("}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks) + "\n"


def _write_synthetic_bsp(
    dest: Path,
    entities: list[dict[str, Any]],
    model_boxes: list[list[tuple[tuple[float, float, float], tuple[float, float, float], int]]],
) -> Path:
    """Write a minimal valid Source VBSP v20 binary containing entities and brush models."""
    lumps = _pack_box_brushes(model_boxes)
    lumps[LUMP["ENTITIES"]] = _entities_to_text(entities).encode("latin-1") + b"\x00"

    header_size = 8 + 64 * 16 + 4
    body = bytearray()
    directory: list[tuple[int, int, int, bytes]] = [(0, 0, 0, b"\x00\x00\x00\x00")] * 64

    for idx in range(64):
        raw = lumps.get(idx, b"")
        if raw:
            off = header_size + len(body)
            body.extend(raw)
            ver = 1 if idx == LUMP["LEAFS"] else 0
            directory[idx] = (off, len(raw), ver, b"\x00\x00\x00\x00")

    header = bytearray(struct.pack("<4sI", b"VBSP", 20))
    for off, ln, ver, cc in directory:
        header.extend(struct.pack("<III4s", off, ln, ver, cc))
    header.extend(struct.pack("<I", 1))
    dest.write_bytes(bytes(header + body))
    return dest


def _base_valid_payload_spec() -> tuple[
    list[dict[str, Any]],
    list[list[tuple[tuple[float, float, float], tuple[float, float, float], int]]],
]:
    """Construct a clean, playable 2-checkpoint synthetic Payload map with sealed geometry and 12v12 spawns."""
    SOLID = 1
    # Model 0: world shell (floor at z=0, ceiling at z=320, outer walls around [-900..1500] x [-500..500])
    world_boxes = [
        ((-960, -560, -64), (1560, 560, 0), SOLID),  # floor
        ((-960, -560, 320), (1560, 560, 384), SOLID),  # ceiling
        ((-1024, -560, -64), (-960, 560, 384), SOLID),  # west wall
        ((1560, -560, -64), (1624, 560, 384), SOLID),  # east wall
        ((-960, -624, -64), (1560, -560, 384), SOLID),  # south wall
        ((-960, 560, -64), (1560, 624, 384), SOLID),  # north wall
    ]
    # Model 1: func_tracktrain brush hull (108 x 64 x 90, centered at origin)
    train_box = [((-54, -32, -10), (54, 32, 80), SOLID)]
    # Model 2: trigger_capture_area around train
    cap_box = [((-96, -96, -16), (96, 96, 128), 0)]
    # Model 3: BLU spawn room [-860..-420] x [-260..260] x [0..192]
    blu_room_box = [((-860, -260, 0), (-420, 260, 192), 0)]
    # Model 4: RED spawn room [960..1400] x [-260..260] x [0..192]
    red_room_box = [((960, -260, 0), (1400, 260, 192), 0)]
    # Model 5: setup gate func_door at x=-400 (lifts upward +128)
    gate_box = [((-412, -96, 0), (-388, 96, 128), SOLID)]
    # Model 6: trigger_multiple around setup/spawn door (not required for setup gate, used in door tests)
    resupply_blu_box = [((-850, 180, 0), (-780, 250, 112), 0)]
    resupply_red_box = [((1320, 180, 0), (1390, 250, 112), 0)]

    model_boxes = [
        world_boxes,
        train_box,
        cap_box,
        blu_room_box,
        red_room_box,
        gate_box,
        resupply_blu_box,
        resupply_red_box,
    ]

    entities: list[dict[str, Any]] = [
        {"classname": "worldspawn", "skyname": "sky_tf2_04"},
        {"classname": "tf_gamerules", "targetname": "tf_gamerules", "origin": "0 0 240"},
        {
            "classname": "team_control_point_master",
            "targetname": "pl_cp_master",
            "origin": "32 0 240",
            "cpm_restrict_team_cap_win": "2",
        },
        {
            "classname": "game_round_win",
            "targetname": "pl_red_win",
            "origin": "64 0 240",
            "TeamNum": "2",
            "force_map_reset": "1",
        },
        {
            "classname": "game_round_win",
            "targetname": "pl_blu_win",
            "origin": "96 0 240",
            "TeamNum": "3",
            "force_map_reset": "1",
        },
        {
            "classname": "team_round_timer",
            "targetname": "pl_round_timer",
            "origin": "128 0 240",
            "timer_length": "300",
            "setup_length": "10",
            "OnFinished": "pl_red_win,RoundWin,,0,-1",
            "OnSetupFinished": "setup_gate,Open,,0,1",
        },
        {
            "classname": "func_door",
            "targetname": "setup_gate",
            "model": "*5",
            "movedir": "-90 0 0",
            "speed": "128",
            "lip": "0",
        },
        {
            "classname": "team_train_watcher",
            "targetname": "pl_watcher",
            "origin": "0 0 200",
            "StartDisabled": "0",
            "train": "pl_train",
            "start_node": "pl_path_1",
            "goal_node": "pl_path_4",
            "linked_pathtrack_1": "pl_path_2",
            "linked_cp_1": "pl_cp_1",
            "linked_pathtrack_2": "pl_path_4",
            "linked_cp_2": "pl_cp_2",
        },
        {
            "classname": "func_tracktrain",
            "targetname": "pl_train",
            "model": "*1",
            "origin": "-256 0 16",
            "target": "pl_path_1",
            "orientationtype": "1",
            "height": "0",
            "startspeed": "90",
        },
        {
            "classname": "prop_dynamic",
            "targetname": "pl_bomb_cart",
            "parentname": "pl_train",
            "model": "models/props_trainyard/bomb_cart.mdl",
            "origin": "-256 0 32",
            "angles": "0 180 0",
            "solid": "0",
        },
        {
            "classname": "trigger_capture_area",
            "targetname": "pl_cap_area",
            "parentname": "pl_train",
            "model": "*2",
            "origin": "-256 0 16",
            "area_cap_point": "pl_cp_1",
        },
        {
            "classname": "team_control_point",
            "targetname": "pl_cp_1",
            "origin": "192 0 40",
            "point_index": "0",
            "point_default_owner": "2",
            "team_previouspoint_3_0": "pl_cp_1",
            "OnCapTeam2": "pl_cap_area,SetControlPoint,pl_cp_2,0.05,-1",
        },
        {
            "classname": "team_control_point",
            "targetname": "pl_cp_2",
            "origin": "768 0 40",
            "point_index": "1",
            "point_default_owner": "2",
            "team_previouspoint_3_0": "pl_cp_1",
        },
        {
            "classname": "path_track",
            "targetname": "pl_path_1",
            "origin": "-256 0 16",
            "target": "pl_path_2",
        },
        {
            "classname": "path_track",
            "targetname": "pl_path_2",
            "origin": "192 0 16",
            "target": "pl_path_3",
            "OnPass": [
                "pl_cap_area,CaptureCurrentCP,,0,1",
                "pl_round_timer,AddTime,120,0,1",
            ],
        },
        {
            "classname": "path_track",
            "targetname": "pl_path_3",
            "origin": "480 0 16",
            "target": "pl_path_4",
        },
        {
            "classname": "path_track",
            "targetname": "pl_path_4",
            "origin": "768 0 16",
            "OnPass": [
                "pl_cap_area,CaptureCurrentCP,,0,1",
                "pl_blu_win,RoundWin,,0.25,1",
            ],
        },
        {
            "classname": "func_respawnroom",
            "targetname": "blu_room",
            "model": "*3",
            "TeamNum": "3",
            "StartDisabled": "0",
        },
        {
            "classname": "func_respawnroom",
            "targetname": "red_room",
            "model": "*4",
            "TeamNum": "2",
            "StartDisabled": "0",
        },
        {
            "classname": "func_regenerate",
            "targetname": "blu_regen",
            "model": "*6",
            "TeamNum": "3",
        },
        {
            "classname": "func_regenerate",
            "targetname": "red_regen",
            "model": "*7",
            "TeamNum": "2",
        },
    ]

    # 12 non-overlapping BLU spawns inside blu_room (2 rows x 6 cols, spaced 64 HU apart)
    for row in range(2):
        for col in range(6):
            entities.append(
                {
                    "classname": "info_player_teamspawn",
                    "targetname": "blu_spawns",
                    "TeamNum": "3",
                    "StartDisabled": "0",
                    "origin": f"{-760 + row * 96} {-160 + col * 64} 16",
                    "angles": "0 0 0",
                }
            )
    # 12 non-overlapping RED spawns inside red_room
    for row in range(2):
        for col in range(6):
            entities.append(
                {
                    "classname": "info_player_teamspawn",
                    "targetname": "red_spawns",
                    "TeamNum": "2",
                    "StartDisabled": "0",
                    "origin": f"{1040 + row * 96} {-160 + col * 64} 16",
                    "angles": "0 180 0",
                }
            )

    return entities, model_boxes


@unittest.skipUnless(_HAS_STUDIO_DEPS, "Optional studio dependencies (numpy/scipy) not installed")
class TestCompiledAuditSynthetic(unittest.TestCase):
    def test_team_barriers_change_after_capture_and_do_not_modify_the_base_graph(self):
        import numpy as np
        from scipy.sparse import csr_matrix

        from tf2_forge.audit.compiled_walk import _team_barriers
        from tf2_forge.studio.walk import Walk

        w = Walk.__new__(Walk)
        w.F = np.zeros(3)
        w.x = np.array([-60, 0, 60])
        w.y = np.zeros(3)
        graph = csr_matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)
        w.matrix = lambda kinds, rev: graph.T.tocsr() if rev else graph
        gate = SimpleNamespace(
            cls="func_respawnroomvisualizer", on=True, alive=True, e={"respawnroomname": "room", "model": "*1"}
        )
        room = SimpleNamespace(cls="func_respawnroom", on=True, team="2")
        sim = SimpleNamespace(nodes=[gate], find=lambda name: [room] if name == "room" else [])
        models = [None, {"mins": np.array([-1, -20, 0]), "maxs": np.array([1, 20, 100])}]
        for owner, enemy in [("2", "3"), ("3", "2")]:
            room.team = owner
            blocked = _team_barriers(w, sim, models)
            self.assertTrue(np.isinf(w.times([0], blocked=blocked[enemy])[2]))
            self.assertTrue(np.isinf(w.times([2], rev=True, blocked=blocked[enemy])[0]))
            self.assertTrue(np.all(np.isinf(w.times([1], blocked=blocked[enemy]))))
            self.assertEqual(w.times([0], blocked=blocked[owner])[2], 2)
        gate.on = False
        self.assertFalse(_team_barriers(w, sim, models)["2"].any())

    def test_distant_track_node_is_not_counted_as_reaching_the_checkpoint(self):
        from tf2_forge.audit.compiled_walk import _objective_nodes

        chain = [SimpleNamespace(e=SimpleNamespace(origin=(x, 0, 0))) for x in (-640, 0, 960)]
        walk = SimpleNamespace(node=lambda pos, **kwargs: 1 if abs(pos[0]) > 100 else -1)
        self.assertEqual(_objective_nodes(walk, chain, 1, 0), [])
        walk.node = lambda pos, **kwargs: 2 if pos[0] == 64 else -1
        self.assertEqual(_objective_nodes(walk, chain, 1, 0), [2])

    def _audit_spec(
        self,
        entities: list[dict[str, Any]],
        model_boxes: list[list[tuple[tuple[float, float, float], tuple[float, float, float], int]]],
        *,
        deep: bool = False,
        name: str = "pl_synth_test.bsp",
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            bsp_path = _write_synthetic_bsp(Path(tmp) / name, entities, model_boxes)
            result = audit_compiled(bsp_path, None, deep=deep)
        # Contract: strict JSON-native types (no numpy scalars, no NaN/Inf)
        encoded = json.dumps(result, allow_nan=False)
        self.assertIsInstance(encoded, str)
        self.assertIn("findings", result)
        self.assertIn("stats", result)
        self.assertIn("limitations", result)
        return result

    def _codes(self, result: dict[str, Any], severity: str | None = None) -> set[str]:
        return {f["code"] for f in result["findings"] if severity is None or f["severity"] == severity}

    def test_named_round_needs_both_starting_groups(self) -> None:
        entities, boxes = _base_valid_payload_spec()
        entities.append({"classname": "team_control_point_round", "targetname": "round_a"})

        def missing():
            return [
                f
                for f in self._audit_spec(entities, boxes)["findings"]
                if f["code"] == "payload.round_spawn_binding" and f["severity"] == "error"
            ]

        self.assertEqual(len(missing()), 2)
        for e in entities:
            if e["classname"] == "info_player_teamspawn" and e.get("TeamNum") == "2":
                e["round_redspawn"] = "ROUND_A"
        self.assertEqual(len(missing()), 1)
        self.assertIn("round_bluespawn", missing()[0]["message"])
        for e in entities:
            if e["classname"] == "info_player_teamspawn" and e.get("TeamNum") == "3":
                e["round_bluespawn"] = "round_a"
        self.assertFalse(missing())

    def test_unbound_round_still_reports_deep_return_times(self) -> None:
        entities, boxes = _base_valid_payload_spec()
        entities.append({"classname": "team_control_point_round", "targetname": "round_a"})
        result = self._audit_spec(entities, boxes, deep=True)
        self.assertFalse(result["ok"])
        errors = [f["code"] for f in result["findings"] if f["severity"] == "error"]
        self.assertEqual(errors, ["payload.round_spawn_binding"] * 2)
        # RED starts just beyond the last point. BLU must cross the map.
        final = result["stats"]["stages"][-1]
        self.assertGreater(final["blu_time_s"], final["red_time_s"])

    def test_non_payload_map_skips_gracefully(self) -> None:
        ents = [
            {"classname": "worldspawn", "skyname": "sky_tf2_04"},
            {"classname": "info_player_teamspawn", "TeamNum": "3", "origin": "0 0 16"},
            {"classname": "info_player_teamspawn", "TeamNum": "2", "origin": "256 0 16"},
        ]
        boxes = [[((-512, -512, -64), (512, 512, 0), 1)]]
        res = self._audit_spec(ents, boxes, deep=True, name="koth_synth.bsp")
        self.assertTrue(res["ok"])
        self.assertFalse(res["is_payload"])
        self.assertTrue(res["skipped"])
        self.assertEqual(res["findings"], [])
        self.assertTrue(res["limitations"])

    def test_valid_synthetic_payload_passes_fast_and_deep(self) -> None:
        ents, boxes = _base_valid_payload_spec()
        res_fast = self._audit_spec(ents, boxes, deep=False)
        self.assertTrue(res_fast["ok"], res_fast["findings"])
        self.assertTrue(res_fast["is_payload"])
        self.assertFalse(res_fast["skipped"])
        self.assertEqual(res_fast["stats"]["finding_counts"]["error"], 0)
        self.assertEqual(res_fast["stats"]["finding_counts"]["warning"], 0)
        self.assertEqual(len(res_fast["stats"]["stages"]), 2)
        self.assertEqual(res_fast["stats"]["simulation"]["captured_order"], ["pl_cp_1", "pl_cp_2"])

        res_deep = self._audit_spec(ents, boxes, deep=True)
        self.assertTrue(res_deep["ok"], res_deep["findings"])
        self.assertEqual(res_deep["stats"]["finding_counts"]["error"], 0)
        self.assertEqual(res_deep["stats"]["finding_counts"]["warning"], 0)
        self.assertTrue(res_deep["stats"]["deep_walk"]["enabled"])
        self.assertEqual(res_deep["stats"]["deep_walk"]["stages_analyzed"], 2)
        for st in res_deep["stats"]["stages"]:
            self.assertIsNotNone(st["blu_time_s"])
            self.assertIsNotNone(st["red_time_s"])
            self.assertGreater(st["walk_only_coverage_pct"], 80.0)
            self.assertEqual(st["softlock_clusters"], 0)

    def test_invalid_control_disabled_watcher_and_broken_chain_and_cp_refs(self) -> None:
        # Case 1: all watchers StartDisabled=1
        ents, boxes = _base_valid_payload_spec()
        for e in ents:
            if e["classname"] == "team_train_watcher":
                e["StartDisabled"] = "1"
        res = self._audit_spec(ents, boxes)
        self.assertFalse(res["ok"])
        self.assertIn("payload.no_enabled_watcher", self._codes(res, "error"))

        # Case 2: cycle in path_track + invalid linked_cp + master allows RED instant win
        ents2, boxes2 = _base_valid_payload_spec()
        for e in ents2:
            if e.get("targetname") == "pl_path_3":
                e["target"] = "pl_path_1"
            if e["classname"] == "team_train_watcher":
                e["linked_cp_2"] = "nonexistent_cp"
            if e["classname"] == "team_control_point_master":
                e["cpm_restrict_team_cap_win"] = "0"
        res2 = self._audit_spec(ents2, boxes2)
        self.assertFalse(res2["ok"])
        errs = self._codes(res2, "error")
        self.assertIn("payload.track_cycle", errs)
        self.assertIn("payload.goal_node_unreachable", errs)
        self.assertIn("payload.invalid_linked_cp", errs)
        self.assertIn("payload.master_allows_red_instant_win", errs)

        # Case 3: out-of-order checkpoints
        ents3, boxes3 = _base_valid_payload_spec()
        for e in ents3:
            if e["classname"] == "team_train_watcher":
                e["linked_pathtrack_1"] = "pl_path_3"
                e["linked_pathtrack_2"] = "pl_path_2"
        res3 = self._audit_spec(ents3, boxes3)
        self.assertIn("payload.checkpoints_out_of_order", self._codes(res3, "error"))

    def test_invalid_control_cart_orientation_clearance_bed_and_doors(self) -> None:
        ents, boxes = _base_valid_payload_spec()
        # Sideways func_tracktrain hull (dy=120 > dx=60)
        boxes[1] = [((-30, -60, -10), (30, 60, 80), 1)]
        # Solid world pillar blocking the cart track around x=350, y=0
        boxes[0].append(((320, -24, 0), (380, 24, 140), 1))
        # Backwards bomb_cart.mdl yaw=0 instead of 180
        for e in ents:
            if e.get("targetname") == "pl_bomb_cart":
                e["angles"] = "0 0 0"
            # Sharp 90 deg kink on pl_path_3
            if e.get("targetname") == "pl_path_3":
                e["origin"] = "480 200 16"
            # Broken setup gate with lip=200 (zero travel)
            if e.get("targetname") == "setup_gate":
                e["lip"] = "200"

        # Add a trigger_multiple way off in a corner targeting setup_gate
        boxes.append([((1100, 350, 0), (1200, 450, 128), 0)])
        trig_model = f"*{len(boxes) - 1}"
        ents.append(
            {
                "classname": "trigger_multiple",
                "targetname": "misaligned_door_trig",
                "model": trig_model,
                "OnStartTouch": "setup_gate,Open,,0,-1",
            }
        )

        res = self._audit_spec(ents, boxes, deep=False)
        warns = self._codes(res, "warning")
        self.assertIn("payload.train_hull_orientation_risk", warns)
        self.assertIn("payload.cart_prop_orientation_risk", warns)
        self.assertIn("payload.track_sharp_turn", warns)
        self.assertIn("payload.cart_clearance_risk", warns)
        self.assertIn("payload.door_zero_travel", warns)
        self.assertIn("payload.door_trigger_misaligned", warns)

        # Floating track over void (remove floor under track segment x > 300)
        ents_float, boxes_float = _base_valid_payload_spec()
        boxes_float[0][0] = ((-960, -560, -64), (250, 560, 0), 1)
        res_float = self._audit_spec(ents_float, boxes_float, deep=False)
        self.assertIn("payload.track_missing_bed_support", self._codes(res_float, "warning"))

    def test_invalid_control_spawn_handoff_room_mismatch_setteam_and_resets(self) -> None:
        # Case 1: CP1 disables BLU spawns without enabling new ones + RED spawn placed in BLU room + force_map_reset=0
        ents, boxes = _base_valid_payload_spec()
        for e in ents:
            if e.get("targetname") == "pl_path_2":
                e["OnPass"].append("blu_spawns,Disable,,0,1")
            if e.get("targetname") == "pl_blu_win":
                e["force_map_reset"] = "0"
        # Add an active RED spawn inside BLU's room
        ents.append(
            {
                "classname": "info_player_teamspawn",
                "targetname": "bad_red_spawn",
                "controlpoint": "missing_point",
                "TeamNum": "2",
                "StartDisabled": "0",
                "origin": "-600 0 16",
            }
        )
        # Add logic_auto with OnMapSpawn only (no OnMultiNewRound)
        ents.append(
            {
                "classname": "logic_auto",
                "origin": "0 0 220",
                "OnMapSpawn": "setup_gate,Close,,0,-1",
            }
        )
        res = self._audit_spec(ents, boxes, deep=False)
        self.assertFalse(res["ok"])
        self.assertIn("payload.no_active_spawns", self._codes(res, "error"))
        self.assertIn("payload.spawn_invalid_associated_cp", self._codes(res, "error"))
        self.assertIn("payload.spawn_room_team_mismatch", self._codes(res, "error"))
        self.assertIn("payload.round_reset_disabled", self._codes(res, "warning"))
        self.assertIn("payload.logic_auto_no_round_reset", self._codes(res, "warning"))

        # Case 2: Valid Frontier-style SetTeam flip on shared spawns + Enable on StartDisabled func_respawnroom
        ents_flip, boxes_flip = _base_valid_payload_spec()
        boxes_flip.append([((50, -260, 0), (350, 260, 192), 0)])
        mid_model = f"*{len(boxes_flip) - 1}"
        ents_flip.append(
            {
                "classname": "func_respawnroom",
                "targetname": "mid_room",
                "model": mid_model,
                "TeamNum": "2",
                "StartDisabled": "1",
            }
        )
        for row in range(2):
            for col in range(6):
                ents_flip.append(
                    {
                        "classname": "info_player_teamspawn",
                        "targetname": "mid_spawns",
                        "TeamNum": "2",
                        "StartDisabled": "1",
                        "origin": f"{120 + row * 96} {-160 + col * 64} 16",
                    }
                )
        for e in ents_flip:
            if e.get("targetname") == "pl_path_2":
                e["OnPass"].extend(
                    [
                        "blu_spawns,Disable,,0,1",
                        "mid_room,Enable,,0,1",
                        "mid_room,SetTeam,3,0,1",
                        "mid_spawns,SetTeam,3,0,1",
                        "mid_spawns,Enable,,0,1",
                    ]
                )
        res_flip = self._audit_spec(ents_flip, boxes_flip, deep=False)
        self.assertTrue(res_flip["ok"], res_flip["findings"])
        self.assertEqual(res_flip["stats"]["stages"][1]["blu_spawns"], 12)
        self.assertEqual(res_flip["stats"]["stages"][1]["blu_rooms"], ["mid_room"])

        # Case 3: Disabled path_track that never re-enables stalls the cart
        ents_stuck, boxes_stuck = _base_valid_payload_spec()
        for e in ents_stuck:
            if e.get("targetname") == "pl_path_3":
                e["spawnflags"] = "1"  # Start Disabled
        res_stuck = self._audit_spec(ents_stuck, boxes_stuck, deep=False)
        self.assertFalse(res_stuck["ok"])
        self.assertIn("payload.cart_stuck", self._codes(res_stuck, "error"))
        self.assertIn("payload.capture_sequence_mismatch", self._codes(res_stuck, "error"))

    def test_invalid_control_deep_walk_jump_only_unreachable_and_softlock(self) -> None:
        # Case 1: 48 HU step wall across the entire map at x=-300 -> BLU must jump to reach CP1 (walk-only fails)
        ents, boxes = _base_valid_payload_spec()
        boxes[0].append(((-320, -560, 0), (-296, 560, 48), 1))
        # Tall 256 HU wall sealing RED room off completely at x=920 -> RED cannot reach CP1 at all
        boxes[0].append(((900, -560, 0), (932, 560, 320), 1))
        res = self._audit_spec(ents, boxes, deep=True)
        self.assertFalse(res["ok"])
        self.assertIn("payload.cp_requires_jump", self._codes(res, "warning"))
        self.assertIn("payload.cp_unreachable", self._codes(res, "error"))
        st1 = res["stats"]["stages"][0]
        self.assertIsNotNone(st1["blu_time_s"])
        self.assertIsNone(st1["blu_walk_only_time_s"])
        self.assertIsNone(st1["red_time_s"])

        # Case 2: Deep 128 HU one-way softlock pit (no trigger_hurt) -> flagged as payload.potential_softlock
        ents_pit, boxes_pit = _base_valid_payload_spec()
        # Replace floor with solid slabs down to z=-160 surrounding a 200x200 pit at x=[300..500], y=[250..450]
        boxes_pit[0] = [
            ((-960, -560, -160), (300, 560, 0), 1),  # west floor
            ((500, -560, -160), (1560, 560, 0), 1),  # east floor
            ((300, -560, -160), (500, 250, 0), 1),  # south of pit
            ((300, 450, -160), (500, 560, 0), 1),  # north of pit
            ((280, 230, -160), (520, 470, -128), 1),  # pit floor 128 HU down (> CJUMP=72)
            ((-960, -560, 320), (1560, 560, 384), 1),  # ceiling
            ((-1024, -560, -160), (-960, 560, 384), 1),
            ((1560, -560, -160), (1624, 560, 384), 1),
            ((-960, -624, -160), (1560, -560, 384), 1),
            ((-960, 560, -160), (1560, 624, 384), 1),
        ]
        res_pit = self._audit_spec(ents_pit, boxes_pit, deep=True)
        self.assertIn("payload.potential_softlock", self._codes(res_pit, "warning"))
        self.assertGreater(res_pit["stats"]["stages"][0]["softlock_clusters"], 0)

        # Case 3: Same pit WITH lethal trigger_hurt -> excluded as intentional death pit, NOT softlock
        boxes_pit.append([((300, 250, -128), (500, 450, -16), 0)])
        hurt_model = f"*{len(boxes_pit) - 1}"
        ents_pit.append(
            {
                "classname": "trigger_hurt",
                "targetname": "death_pit",
                "model": hurt_model,
                "damage": "500",
            }
        )
        res_hurt = self._audit_spec(ents_pit, boxes_pit, deep=True)
        self.assertNotIn("payload.potential_softlock", self._codes(res_hurt, "warning"))


if __name__ == "__main__":
    unittest.main()
