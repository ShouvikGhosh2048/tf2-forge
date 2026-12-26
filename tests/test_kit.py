"""Unit tests for tf2_forge.maps.kit and the pl_forge_quarry example map."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from tf2_forge.maps.builder import MapBuilder, load_map_script
from tf2_forge.maps.kit import (
    MAT_CLIP,
    Opening,
    PayloadStage,
    ResupplySpec,
    SpawnExit,
    TrackPlan,
    abox,
    add_beam,
    add_deck,
    add_detail,
    add_gable_roof,
    add_moving_gate,
    add_multi_exit_spawn,
    add_playerclip,
    add_prism,
    add_railing,
    add_shell,
    add_stairs,
    add_wall_cutouts,
    carve_boxes,
    configure_payload_stages,
    emit_boxes,
    floor_height_at,
    hook_on_capture,
    hook_on_reset,
    make_beam,
    make_prism,
    place_on_ground,
    place_pickup_on_ground,
    place_prop_on_ground,
)
from tf2_forge.maps.validate import validate_vmf_structure
from tf2_forge.maps.vmf import Entity


def _minimal_sealed_builder() -> MapBuilder:
    m = MapBuilder()
    m.add_skybox_shell((-1024, -1024, 0), (1024, 1024, 512))
    m.add_sun()
    m.add_team_spawn("blu", (-900, 0, 16))
    return m


def _box_volume(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> float:
    return (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])


class TestKitGeometryPrimitives(unittest.TestCase):
    def test_carve_boxes_preserves_volume_and_applies_cut_material(self) -> None:
        slab = abox(
            (0, 0, 0),
            (256, 256, 64),
            "CONCRETE/CONCRETEWALL011",
            face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        )
        hole = (64, 64, -1, 192, 192, 65, "METAL/IBEAM001")
        pieces = carve_boxes([slab], [hole])
        self.assertEqual(len(pieces), 4)

        total_vol = sum(_box_volume(p.mins, p.maxs) for p in pieces)
        expected_vol = _box_volume((0, 0, 0), (256, 256, 64)) - (128 * 128 * 64)
        self.assertAlmostEqual(total_vol, expected_vol, places=3)

        # Exposed interior cut faces carry the cut material; top faces preserve floor material
        self.assertTrue(all(p.face_mats[5] == "CONCRETE/CONCRETEFLOOR003" for p in pieces))
        self.assertTrue(any("METAL/IBEAM001" in p.face_mats[:4] for p in pieces))

        m = _minimal_sealed_builder()
        emitted = emit_boxes(m, pieces, detail=False)
        self.assertEqual(len(emitted), 4)
        self.assertEqual([d for d in validate_vmf_structure(m.build()) if d.severity == "error"], [])

    def test_single_opening_table_drives_shell_walls_frames_and_glass(self) -> None:
        m = _minimal_sealed_builder()
        openings = [
            Opening.centered("s", center=0, width=128, z0=0, z1=144, label="door_s"),
            Opening(
                "n", a0=-96, a1=96, z0=64, z1=160, sill=True, glass_material="GLASS/GLASSWINDOW001A", label="win_n"
            ),
            Opening("w", a0=-64, a1=64, z0=0, z1=144, frame=False, label="open_w"),
        ]
        brushes = add_shell(
            m,
            (-256, -256, 0),
            (256, 256, 256),
            wall_thickness=16,
            openings=openings,
            floor_material="CONCRETE/CONCRETEFLOOR003",
            roof_material="METAL/IMETAL005",
            label="test_house",
        )
        self.assertGreater(len(brushes), 10)
        vmf = m.build()
        self.assertEqual([d for d in validate_vmf_structure(vmf) if d.severity == "error"], [])

        detail_ents = [e for e in vmf.entities if e.classname == "func_detail"]
        self.assertEqual(len(detail_ents), 2)  # s (frame) + n (frame+sill+glass); w has frame=False
        glass_faces = [
            s.material
            for ent in detail_ents
            for br in ent.brushes
            for s in br.sides
            if s.material == "GLASS/GLASSWINDOW001A"
        ]
        self.assertEqual(len(glass_faces), 2)

    def test_stairs_all_directions_open_and_solid_with_playerclip(self) -> None:
        for direction in ("+x", "-x", "+y", "-y"):
            for solid in (True, False):
                with self.subTest(direction=direction, solid=solid):
                    m = _minimal_sealed_builder()
                    res = add_stairs(
                        m,
                        (-128, -96, 0),
                        (128, 96, 128),
                        ascend_toward=direction,
                        solid=solid,
                        rails="lr",
                        step_height=16.0,
                        label=f"st_{direction}",
                    )
                    self.assertGreaterEqual(len(res["steps"]), 8)
                    self.assertEqual(len(res["clips"]), 2)
                    self.assertTrue(all(s.material == MAT_CLIP for b in res["clips"] for s in b.sides))
                    self.assertGreater(len(res["rails"]), 0)
                    errors = [d for d in validate_vmf_structure(m.build()) if d.severity == "error"]
                    self.assertEqual(errors, [], f"Errors for stairs {direction} solid={solid}: {errors}")

    def test_deck_prisms_beams_gable_and_railing_pass_validation(self) -> None:
        m = _minimal_sealed_builder()
        add_deck(m, -192, -128, 192, 128, z=128, joist_spacing=96, rails="nsew", label="catwalk")
        posts = [b for e in m.vmf.entities for b in e.brushes if "_post_" in b.label]
        self.assertTrue(posts)
        self.assertEqual(len(posts), len({tuple(s.p1 for s in b.sides) for b in posts}))
        add_prism(m, [(-64, 0), (64, 0), (0, 64)], -32, 32, axis="y", label="tri_y")
        add_prism(m, [(0, 0), (64, 0), (64, 64), (0, 32)], 128, 192, axis="x", label="trap_x")
        add_prism(m, [(200, 0), (264, 0), (232, 64)], 0, 96, axis="z", label="col_z")
        add_beam(m, (-128, -128, 0), (128, 128, 192), 10, 14, label="diag_beam")
        add_beam(m, (0, 0, 0), (0, 0, 128), 12, 12, label="vert_beam")
        add_gable_roof(m, -256, -256, 256, 256, z=256, rise=64, ridge_axis="x", label="roof_x")
        add_gable_roof(m, -256, 300, 0, 500, z=256, rise=48, ridge_axis="y", label="roof_y")
        add_railing(m, [(300, -100, 0), (450, -100, 0), (450, 50, 64)], label="poly_rail")

        errors = [d for d in validate_vmf_structure(m.build()) if d.severity == "error"]
        self.assertEqual(errors, [])

    def test_ground_contact_handles_flat_ramps_detail_and_below_z(self) -> None:
        m = _minimal_sealed_builder()
        # World ramp rising Z=0..128 across X=0..256
        m.add_ramp((0, -64, 0), (256, 64, 128), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003")
        # Detail deck overhead at Z=256
        add_deck(m, 0, -64, 256, 64, z=256, label="upper_deck")
        # Playerclip above deck should be ignored
        add_playerclip(m, (0, -64, 256), (256, 64, 400))

        # Uncapped query sees the detail deck at Z=256 (ignoring playerclip!)
        self.assertAlmostEqual(floor_height_at(m, 128, 0) or -1, 256.0, places=2)
        # Capped query below Z=200 hits exact midpoint of ramp at Z=64!
        self.assertAlmostEqual(floor_height_at(m, 128, 0, below_z=200.0) or -1, 64.0, places=2)
        # Quarter point of ramp hits Z=32
        self.assertAlmostEqual(floor_height_at(m, 64, 0, below_z=200.0) or -1, 32.0, places=2)

        prop = place_prop_on_ground(m, "models/props_2fort/miningcrate001.mdl", 128, 0, below_z=200.0)
        self.assertEqual(prop.properties["origin"], "128 0 64")
        pickup = place_pickup_on_ground(m, "health_medium", 128, 0, below_z=200.0)
        self.assertEqual(pickup.properties["origin"], "128 0 68")

    def test_geometry_rejects_bad_inputs(self) -> None:
        m = _minimal_sealed_builder()
        with self.assertRaises(ValueError):
            add_detail(m, [])
        with self.assertRaises(ValueError):
            abox((10, 0, 0), (10, 64, 64), "CONCRETE/CONCRETEWALL011")
        with self.assertRaises(ValueError):
            abox((0, 0, 0), (64, 64, 64), "CONCRETE/CONCRETEWALL011", face_materials={"bogus": "METAL/IBEAM001"})
        with self.assertRaises(ValueError):
            Opening("x", 0, 64, 0, 128)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Opening("n", 64, 32, 0, 128)
        with self.assertRaises(ValueError):
            add_shell(m, (0, 0, 0), (24, 256, 128), wall_thickness=16)  # too narrow
        with self.assertRaises(ValueError):
            add_shell(m, (0, 0, 0), (256, 256, 128), sides="ns", openings=[Opening("e", 32, 96, 0, 96)])
        # Concave polygon rejected by make_prism
        with self.assertRaises(ValueError):
            make_prism([(0, 0), (100, 0), (50, 20), (100, 100), (0, 100)], 0, 64)
        with self.assertRaises(ValueError):
            make_prism([(0, 0), (64, 0)], 0, 64)
        with self.assertRaises(ValueError):
            make_beam((0, 0, 0), (0, 0, 0), 8, 8)
        with self.assertRaises(ValueError):
            make_beam((0, 0, 0), (64, 0, 0), 0, 8)
        with self.assertRaises(ValueError):
            add_stairs(m, (0, 0, 0), (128, 64, 64), ascend_toward="+x", rails="z")
        with self.assertRaises(ValueError):
            add_wall_cutouts(m, (0, 0, 0), (64, 16, 128), side="bad", openings=[])  # type: ignore[arg-type]
        # No ground outside shell
        empty = MapBuilder()
        with self.assertRaises(ValueError):
            place_on_ground(empty, 0, 0)

    def test_track_plan_builds_payload_args_and_rejects_bad_inputs(self) -> None:
        plan = (
            TrackPlan((0, 0, 0), heading=0.0)
            .straight(512)
            .turn_left(90)
            .straight(512)
            .mark("Point A")
            .straight(256, dz=64)
            .mark("Point B")
        )
        pts, cps = plan.to_payload_args()
        self.assertEqual(len(pts), 4)
        self.assertEqual(cps, [(2, "Point A"), (3, "Point B")])
        self.assertAlmostEqual(plan.total_length(), 512 + 512 + math.hypot(256, 64), places=2)

        with self.assertRaises(ValueError):
            TrackPlan((0, 0, 0)).mark("Start")
        with self.assertRaises(ValueError):
            TrackPlan((0, 0, 0)).straight(-10)
        with self.assertRaises(ValueError):
            TrackPlan((0, 0, 0)).straight(128).to_payload_args()
        with self.assertRaises(ValueError):
            TrackPlan((0, 0, 0)).straight(128).mark("A").mark("Duplicate")


class TestKitGameplaySpawnsAndPayload(unittest.TestCase):
    def test_multi_exit_spawn_has_unclamped_spaced_slots_and_filtered_doors(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-1024, -1024, 0), (1024, 1024, 512))
        m.add_sun()
        # Wide 512-HU room with a deliberately NARROW 96-HU exit: slots must NOT clamp to exit width!
        room = add_multi_exit_spawn(
            m,
            "blu",
            mins=(-512, -256, 0),
            maxs=(-192, 256, 224),
            name="blu_test_spawn",
            spawn_count=12,
            min_spawn_spacing=64.0,
            exits=[
                SpawnExit.centered("e", center=-128, width=96, label="main"),
                SpawnExit.centered("n", center=-352, width=128, kind="setup_gate", label="gate"),
                SpawnExit.centered("s", center=-352, width=128, one_way=True, label="drop"),
            ],
            lockers=[ResupplySpec("w", pos=0)],
            lock_during_setup=True,
        )
        vmf = m.build()
        self.assertEqual([d for d in validate_vmf_structure(vmf) if d.severity == "error"], [])
        self.assertEqual(len(room.spawn_origins), 12)
        self.assertEqual(len(room.visualizers), 3)
        self.assertEqual(len(room.doors), 2)
        self.assertEqual(len(room.door_triggers), 2)
        self.assertEqual(len(room.setup_gates), 1)
        self.assertEqual(len(room.resupply_models), 1)

        # Unclamped: Y spread must exceed the 96-HU main exit width by a wide margin
        ys = [p[1] for p in room.spawn_origins]
        self.assertGreater(max(ys) - min(ys), 300.0)

        # Every pair of spawn points must respect min_spawn_spacing=64
        for i in range(len(room.spawn_origins)):
            for j in range(i + 1, len(room.spawn_origins)):
                dist = math.dist(room.spawn_origins[i], room.spawn_origins[j])
                self.assertGreaterEqual(dist, 63.9)

        # Door triggers must use team filter and start disabled during setup; doors must NOT be touch-open (256)
        trigs = [e for e in vmf.entities if e.classname == "trigger_multiple"]
        self.assertEqual(len(trigs), 2)
        for tr in trigs:
            self.assertEqual(tr.properties["filtername"], room.filter_name)
            self.assertEqual(tr.properties["StartDisabled"], "1")
        doors = [e for e in vmf.entities if e.classname == "func_door"]
        self.assertEqual(len(doors), 3)  # 2 sliding spawn doors + 1 solid setup gate (128x144)
        for dr in doors:
            self.assertEqual(int(dr.properties["spawnflags"]) & 256, 0)

    def test_multi_exit_spawn_rejects_bad_inputs(self) -> None:
        m = _minimal_sealed_builder()
        # Empty exits
        with self.assertRaises(ValueError):
            add_multi_exit_spawn(m, "blu", (-256, -256, 0), (0, 256, 192), exits=[], name="s0")
        # Exit outside wall span
        with self.assertRaises(ValueError):
            add_multi_exit_spawn(
                m,
                "blu",
                (-256, -256, 0),
                (0, 256, 192),
                exits=[SpawnExit("e", 200, 320)],
                name="s1",
            )
        # Overlapping exits on same wall
        with self.assertRaises(ValueError):
            add_multi_exit_spawn(
                m,
                "blu",
                (-256, -256, 0),
                (0, 256, 192),
                exits=[SpawnExit("e", -100, 40), SpawnExit("e", 0, 120)],
                name="s2",
            )
        # Too cramped to fit 12 spawns spaced 64 HU apart
        with self.assertRaises(ValueError):
            add_multi_exit_spawn(
                m,
                "blu",
                (-160, -160, 0),
                (0, 0, 192),
                exits=[SpawnExit("e", -128, -32)],
                name="s3",
                spawn_count=12,
                min_spawn_spacing=64.0,
            )
        # Locker overlapping an exit
        with self.assertRaises(ValueError):
            add_multi_exit_spawn(
                m,
                "blu",
                (-256, -256, 0),
                (0, 256, 192),
                exits=[SpawnExit("e", -64, 64)],
                lockers=[ResupplySpec("e", pos=0)],
                name="s4",
            )

    def test_round_reset_restores_setup_gates_and_reverses_only_the_first_transition(self) -> None:
        for seconds in (0, 60):
            with self.subTest(setup_length=seconds):
                m = MapBuilder()
                blu = add_multi_exit_spawn(
                    m,
                    "blu",
                    (-960, -256, 0),
                    (-640, 256, 224),
                    name="blu",
                    exits=[SpawnExit.centered("e", 0, 160, kind="setup_gate")],
                )
                red = add_multi_exit_spawn(
                    m,
                    "red",
                    (640, -256, 0),
                    (960, 256, 224),
                    name="red",
                    lock_during_setup=True,
                    exits=[SpawnExit.centered("w", 0, 160, kind="setup_gate")],
                )
                gate = add_moving_gate(m, (0, 448, 0), (16, 608, 144), name="yard_gate")
                flank = add_moving_gate(m, (0, 256, 0), (16, 416, 144), name="flank")
                shortcut = add_moving_gate(m, (0, -416, 0), (16, -256, 144), name="shortcut")
                for name in ("early", "late"):
                    m.vmf.add_entity(Entity("logic_relay", {"targetname": name}))
                track = TrackPlan((-512, 0, 0)).straight(320).mark("A").straight(384).mark("B")
                pts, cps = track.straight(320).mark("C").to_payload_args()
                payload = m.add_payload_system(pts, cps, setup_length=seconds)
                stages = [
                    PayloadStage(blu, red),
                    PayloadStage(
                        blu,
                        red,
                        on_enter_open=(flank,),
                        on_enter_close=(shortcut, gate, *blu.setup_gates),
                        on_enter_enable=("late",),
                        on_enter_disable=("early",),
                    ),
                    PayloadStage(
                        blu,
                        red,
                        on_enter_close=(flank,),
                        on_enter_open=(shortcut,),
                        on_enter_disable=("late",),
                        on_enter_enable=("early",),
                    ),
                ]
                wiring = configure_payload_stages(m, payload, stages, setup_gates=[gate])
                by_name = {e.properties.get("targetname"): e for e in m.vmf.entities}
                reset = by_name[wiring.reset_relay].connections
                finish = by_name[wiring.setup_relay].connections
                expected = {"flank": "Close", "shortcut": "Open", "late": "Disable", "early": "Enable"}
                for name, action in expected.items():
                    self.assertEqual([c.input_name for c in reset if c.target == name], [action], name)
                for name in (*blu.setup_gates, *red.setup_gates, gate.name):
                    self.assertEqual(
                        [c.input_name for c in reset if c.target == name], ["Close" if seconds else "Open"]
                    )
                    self.assertEqual([c.input_name for c in finish if c.target == name], ["Open"] if seconds else [])

    def test_configure_payload_stages_handoff_closures_restart_and_bad_inputs(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-1280, -1024, 0), (1280, 1024, 512))
        m.add_sun()

        # Deliberately pass mismatched start_disabled on b2/r1 to prove stage reconciliation fixes it
        b1 = add_multi_exit_spawn(
            m,
            "blu",
            (-1152, -320, 0),
            (-832, 320, 224),
            name="blu_1",
            exits=[SpawnExit.centered("e", 0, 160)],
            lock_during_setup=True,
            start_disabled=False,
        )
        b2 = add_multi_exit_spawn(
            m,
            "blu",
            (-512, 448, 0),
            (-128, 896, 224),
            name="blu_2",
            exits=[SpawnExit.centered("e", 672, 160)],
            start_disabled=False,
        )
        r1 = add_multi_exit_spawn(
            m,
            "red",
            (448, -832, 0),
            (832, -384, 224),
            name="red_1",
            exits=[SpawnExit.centered("w", -608, 160)],
            start_disabled=True,
        )
        r2 = add_multi_exit_spawn(
            m,
            "red",
            (832, -320, 0),
            (1152, 320, 224),
            name="red_2",
            exits=[SpawnExit.centered("w", 0, 160)],
            start_disabled=True,
        )
        gate = add_moving_gate(m, (0, 448, 0), (16, 608, 144), name="test_flank_gate")
        lamp = m.vmf.add_entity(
            Entity(
                classname="env_sprite",
                properties={
                    "targetname": "test_beacon",
                    "origin": "0 528 160",
                    "model": "sprites/light_glow03.vmt",
                },
            )
        )
        self.assertIsNotNone(lamp)

        pts, cps = TrackPlan((-704, 0, 0)).straight(704).mark("Alpha").straight(704).mark("Beta").to_payload_args()
        payload = m.add_payload_system(pts, cps, cart_style="bomb", setup_length=60)

        wiring = configure_payload_stages(
            m,
            payload,
            stages=[
                PayloadStage(b1, r1, blu_wave_time=3.0, red_wave_time=7.0),
                PayloadStage(b2, r2, blu_wave_time=3.0, red_wave_time=8.0, on_enter_open=(gate,)),
            ],
            hook_names=("A", "B"),
        )
        hook_on_capture(m, wiring, "A", "test_beacon", "ShowSprite")
        hook_on_reset(m, wiring, "test_beacon", "HideSprite")

        vmf = m.build()
        self.assertEqual([d for d in validate_vmf_structure(vmf) if d.severity == "error"], [])

        by_name: dict[str, list[Entity]] = {}
        for e in vmf.entities:
            tn = e.properties.get("targetname")
            if tn:
                by_name.setdefault(tn, []).append(e)

        # Stage 0 StartDisabled reconciliation: b1 & r1 active (b1 trig locked for setup); b2 & r2 disabled
        self.assertEqual(by_name[b1.respawnroom][0].properties["StartDisabled"], "0")
        self.assertEqual(by_name[b1.door_triggers[0]][0].properties["StartDisabled"], "1")
        self.assertEqual(by_name[r1.respawnroom][0].properties["StartDisabled"], "0")
        self.assertEqual(by_name[r1.door_triggers[0]][0].properties["StartDisabled"], "0")
        self.assertEqual(by_name[b2.respawnroom][0].properties["StartDisabled"], "1")
        self.assertEqual(by_name[r2.respawnroom][0].properties["StartDisabled"], "1")

        # Setup timer unlocks BLU Stage 0 triggers via setup relay
        setup_relay = by_name[wiring.setup_relay][0]
        self.assertTrue(
            any(c.target == b1.door_triggers[0] and c.input_name == "Enable" for c in setup_relay.connections)
        )

        # CP A capture hook fires BLU advance, RED fallback, eviction teleports, gate open, and beacon
        hook_a = by_name[wiring.capture_hooks["A"]][0]
        a_pairs = {(c.target, c.input_name) for c in hook_a.connections}
        self.assertIn((b1.spawns, "Disable"), a_pairs)
        self.assertIn((b1.doors[0], "Close"), a_pairs)
        self.assertIn((b1.doors[0], "Lock"), a_pairs)
        self.assertIn((b2.spawns, "Enable"), a_pairs)
        self.assertIn((b2.doors[0], "Unlock"), a_pairs)
        self.assertIn((r1.spawns, "Disable"), a_pairs)
        self.assertIn((r2.spawns, "Enable"), a_pairs)
        self.assertIn((gate.name, "Open"), a_pairs)
        self.assertIn(("test_beacon", "ShowSprite"), a_pairs)
        self.assertIn((wiring.evict_triggers[b1.name], "Enable"), a_pairs)
        self.assertIn((wiring.evict_triggers[r1.name], "Enable"), a_pairs)

        # Eviction teleports target the exact next room teleport_dest
        evict_b1 = by_name[wiring.evict_triggers[b1.name]][0]
        self.assertEqual(evict_b1.properties["target"], b2.teleport_dest)
        self.assertEqual(evict_b1.properties["filtername"], b1.filter_name)
        evict_r1 = by_name[wiring.evict_triggers[r1.name]][0]
        self.assertEqual(evict_r1.properties["target"], r2.teleport_dest)

        # Round restart: logic_auto (spawnflags=0) triggers reset_relay restoring Stage 0 & closing gate
        autos = [e for e in vmf.entities if e.classname == "logic_auto"]
        self.assertTrue(
            any(
                a.properties.get("spawnflags") == "0"
                and any(c.output == "OnMultiNewRound" and c.target == wiring.reset_relay for c in a.connections)
                for a in autos
            )
        )
        reset_relay = by_name[wiring.reset_relay][0]
        r_pairs = {(c.target, c.input_name) for c in reset_relay.connections}
        self.assertIn((gate.name, "Close"), r_pairs)
        self.assertIn(("test_beacon", "HideSprite"), r_pairs)
        self.assertIn((wiring.capture_hooks["A"], "Enable"), r_pairs)
        self.assertIn((b1.spawns, "Enable"), r_pairs)
        self.assertIn((b2.spawns, "Disable"), r_pairs)
        self.assertIn((r1.spawns, "Enable"), r_pairs)
        self.assertIn((r2.spawns, "Disable"), r_pairs)

        # Bad input checks
        with self.assertRaises(ValueError):
            PayloadStage(r1, b1)  # swapped teams
        with self.assertRaises(KeyError):
            hook_on_capture(m, wiring, "NO_SUCH_HOOK", gate, "Open")
        with self.assertRaises(ValueError):
            hook_on_capture(m, wiring, "A", "missing_target_xyz", "Open")
        with self.assertRaises(ValueError):
            hook_on_reset(m, wiring, "missing_target_xyz", "Close")
        with self.assertRaises(ValueError):
            configure_payload_stages(
                m,
                payload,
                stages=[PayloadStage(b1, r1, on_enter_open=("nonexistent_gate",))],
            )
        with self.assertRaises(ValueError):
            configure_payload_stages(
                m,
                payload,
                stages=[PayloadStage(b1, r1)],
                hook_names=("OnlyOne",),
            )


class TestPlForgeQuarryExample(unittest.TestCase):
    def test_pl_forge_quarry_structure_wiring_and_gameplay_invariants(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        vmf = load_map_script(repo_root / "maps" / "pl_forge_quarry.py")
        diags = validate_vmf_structure(vmf)
        self.assertEqual(diags, [], f"Expected zero diagnostics for pl_forge_quarry, got: {diags}")

        by_name: dict[str, list[Entity]] = {}
        for e in vmf.entities:
            tn = e.properties.get("targetname")
            if tn:
                by_name.setdefault(tn, []).append(e)

        # Standard bomb cart + 60s setup + 2 checkpoints
        self.assertIn("pl_bomb_cart", by_name)
        self.assertEqual(by_name["pl_bomb_cart"][0].properties["model"], "models/props_trainyard/bomb_cart.mdl")
        self.assertEqual(by_name["pl_round_timer"][0].properties["setup_length"], "60")
        self.assertIn("pl_cp_1", by_name)
        self.assertIn("pl_cp_2", by_name)
        self.assertNotIn("pl_cp_3", by_name)

        # 4 disjoint multi-exit spawn rooms, 12 unclamped spaced slots each
        for room_name in ("blu_spawn_yard", "blu_spawn_forward", "red_spawn_quarry", "red_spawn_pit"):
            spawns = by_name.get(f"{room_name}_spawns", [])
            self.assertEqual(len(spawns), 12, f"{room_name} should have 12 spawn slots")
            coords = [tuple(float(v) for v in s.properties["origin"].split()) for s in spawns]
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    self.assertGreaterEqual(math.dist(coords[i], coords[j]), 63.9)

        # Moving elevated flank gate wired to CP A hook and reset on new round
        self.assertIn("flank_gate_a", by_name)
        hook_a = by_name["pl_hook_a"][0]
        self.assertTrue(any(c.target == "flank_gate_a" and c.input_name == "Open" for c in hook_a.connections))
        reset = by_name["pl_round_reset_relay"][0]
        self.assertTrue(any(c.target == "flank_gate_a" and c.input_name == "Close" for c in reset.connections))

        # Every connection target in the entire map resolves to an existing entity targetname
        all_targets = set(by_name.keys())
        for ent in vmf.entities:
            for conn in ent.connections:
                self.assertIn(
                    conn.target,
                    all_targets,
                    f"Broken I/O link on {ent.classname} ({ent.properties.get('targetname')}): {conn}",
                )


if __name__ == "__main__":
    unittest.main()
