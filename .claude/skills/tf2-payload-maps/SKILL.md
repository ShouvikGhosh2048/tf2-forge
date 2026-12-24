---
name: tf2-payload-maps
description: >-
  Use when designing, upgrading, reviewing, or testing Team Fortress 2 Payload
  (`pl_*`) maps in tf2-forge. Encodes level-design principles learned from
  Valve's `pl_frontier_final` and `pl_odyssey` plus technical Payload cart,
  track, chokepoint, sightline, and live verification contracts.
---

# tf2-payload-maps

Gold-standard design and engineering guide for building playable, visually compelling **Team Fortress 2 Payload (`pl_*`)** maps in `tf2-forge`.

Use this alongside `tf2-map-workflow` (which covers environment setup, asset lookup, clean builds, and `-hijack` reloads).

---

## 1. Macro Scale, Track Pacing & Elevation

Study real Valve single-stage Payload maps before laying out coordinates (measured directly from Valve `.bsp` files):
- **Valve benchmarks** (4 CPs, standard **50 / 70 / 90 HU/s** cart speed at 1x / 2x / 3x cappers):
  - `pl_badwater`: **11,791 HU** total (~2,000–3,700 HU / CP → **40–75s at 1x**, **22–41s at 3x**; full push 3m 58s @ 1x)
  - `pl_upward`: **14,447 HU** total (~3,200–4,600 HU / CP → **63–92s at 1x**, **35–51s at 3x**; full push 4m 49s @ 1x)
  - `pl_frontier_final`: **16,935 HU** total (~2,700–5,000 HU / CP, 68/81/94 HU/s → **40–74s at 1x**, **28–53s at 3x**; full push 4m 11s @ 1x)
  - `pl_odyssey`: **18,842 HU** total (~3,800–5,800 HU / CP → **77–116s at 1x**, **43–64s at 3x**; full push 6m 17s @ 1x)
- **Target scale for full playable Payload maps**: **11,500–17,000 HU** total track length wrapped into a tight **double-S or stacked switchback** so adjacent arenas fold back behind mountain spines or industrial blocks.
- **Checkpoint rhythm & CP 1 rule**: Give every checkpoint **2,200–4,200 HU** of track (**45–80s at 1x**, **25–45s at 3x**). **Never place CP 1 less than 2,000 HU from the start** — give BLU a real initial yard, corner, and gatehouse choke before CP 1.
- **Cart speed**: Use Valve's standard `max_speed=100.0` (the default in `add_payload_system`, yielding exact **50 / 70 / 90 HU/s** at 1x / 2x / 3x cappers).
- **Ramp grades**: Keep cart climbs at **1:3 to 1:4** (`14°–18.4°`, e.g., `512–640` HU run per `160` HU rise) and never paint a 2D track texture (`CONCRETE_TRACK001`) underneath 3D steel rails.

---

## 2. Sightline Control, Carved Corridors & Zero Dead Space

The #1 mistake in programmatic VMF maps is starting with a giant empty rectangular skybox and dropping a few sheds inside it. Valve's `pl_frontier_final` and `pl_odyssey` are **carved out of solid mass**:

1. **Carve corridors snugly around the track — eliminate dead outer margins.**
   - Size the skybox closely to the actual playable footprint (do not leave 1,500+ HU unused dirt quadrants behind cliffs or arenas).
   - Along straight track corridors, hug the rails tightly with buildings, cliffs, and retaining walls (**~280–512 HU** total lane width), opening out to **~640–960 HU** only at major checkpoint arenas — and break up even those arenas with connected building wings, stairs, and cover islands.
   - Aim for **60–85% of the left/right side views** from the cart to be close-in architecture, rock walls, overhangs, or curated scenic vistas — never bare empty tabletops.
2. **Compose large forms before dressing.** Terrain ridges, recessed cliff tiers, connected building wings, and overhead bridges must divide space and frame sightlines *before* adding crates, barrels, or lamps.
3. **Never expose more than 1 checkpoint ahead.** Insert substantial rock spines, angled building wings, or 90° turns between zones. Audit straight stretches at standing eye height (`Z + 68 HU`); a straight `1,800+ HU` bridge or road creates an oppressive sniper sightline unless interrupted by arches, cover, or elevation changes.
4. **Eliminate unintended cliff ledges & seal every non-playable high surface with `TOOLS/TOOLSPLAYERCLIP`.** Never leave narrow mid-height ledges running along outer perimeter walls (which connect first spawn to last spawn as unfair flank highways). Build sheer full-height canyon walls (e.g., two-strata `ROCKWALL004` + `ROCKWALL006` up to uniform `Z = 720 HU` with flush sealed corners) and cap every non-playable mountain mesa, outer canyon rim, spawn gable roof, non-walkable shed/annex roof, overhead archway, conveyor, and tunnel roof with `TOOLS/TOOLSPLAYERCLIP` up to the skybox ceiling (`Z = skybox_max`) so neither team can rocket-jump or build Sentries on unplayable high ground — while keeping intentional ramp-fed high-ground decks walkable. For skyline foliage on flat mesas, use real-trunk trees (`tree01.mdl`, `tree02.mdl` at `Z = mesa_top` — avoid trunkless `tree_pine01.mdl`, which dips `-24.5 HU` below origin).
5. **Fill every dead void and trench between stacked switchbacks.** When folding a double-S track back on itself at different elevations (e.g., `Z=160` quarry beside a `Z=320` finale), extend dividing mountain spines flush to the outer canyon rims and adjacent plateaus — never leave narrow `64–256 HU` cracks or enclosed `Z=0` pits between zones.
6. **Make buildings, gantries & landmarks part of the level fabric.** Avoid standalone 4-wall sheds stranded on open slabs or floating overhead conveyors/bridges (always anchor overhead spans into solid cliffs and steel I-beam support columns). Use pitched/gabled roofs (`add_ramp` wedge pairs), overhangs, recessed doorways, awnings (`models/props_trainyard/awning001.mdl`), windows (`models/props_2fort/window004.mdl`, placed strictly on solid wall bays clear of doorway spans), chimneys, low handrails (`models/props_trainyard/handrail128.mdl` with `solid=0` — never giant 192-HU-tall `sniper_fence01.mdl` as a roof railing), and warm indoor point lights (`255 215 155 320–420`) contrasting against cool outdoor sky ambient. Always verify giant industrial landmark props with `tf2-forge assets info` (e.g. prefer `loading_tower.mdl` / `silo001.mdl` over 3D-skybox-scale `blast_furnace001.mdl` at `1,208 × 1,251 HU`) so props never pierce outer canyon walls or skybox ceilings.

---

## 3. Chokepoints, Flanks, Spawn Flow & Finales

Specify every checkpoint as a real TF2 combat problem:

1. **True 3-lane chokepoints**:
   - **Main Cart Lane**: Framed by an architectural gatehouse, truss bridge, or tunnel portal.
   - **Tactical Flank Route**: Must change the defender's facing or emerge from a *different angle* — a parallel ramp 250 HU beside the main ramp that defenders can cover from the same spot is not a real flank.
   - **Contestable High Ground**: Accessible to *both* teams via readable full-width ramps/stairs, with cover that limits long cross-arena sightlines.
2. **Validate route topology & pit escapability from geometry (never trust comments!)**:
   - Never embed a flank ramp inside a solid platform or cliff brush — and **never overlap a ramp underneath a catwalk/deck slab** (split the upper deck cleanly where the ramp top meets it so players don't smash their heads into the underside!). Verify with coordinates and 3D preview that every stairwell/underpass ramp is 100% clear of adjacent rock spines, platform slabs, and decorative rock props.
   - Give lowered underpass/ravine flanks **two-way exits** (ramps back up to both approaching and forward plateaus) so players who drop down can never get soft-locked.
   - Verify headroom (`>= 128 HU` for players, `>= 256 HU` for Lil' Chew Chew) and walking clearance (`>= 128 HU` doorways/hallways) at every transition.
3. **Plan Valve-spec spawn progression, sliding doors & solid foundations (modeled on `pl_frontier_final` & `pl_odyssey`)**:
   - Never leave initial + forward spawns enabled simultaneously! When a checkpoint unlocks a forward BLU spawn or fallback RED spawn on `OnCapTeam2`, always **`Disable` the old room's `info_player_teamspawn`s** while enabling the new room's spawns, `func_respawnroom`, `func_respawnroomvisualizer`, `trigger_multiple` door trigger, and `func_regenerate` (keep the old room's door trigger enabled so teammates still inside can walk out cleanly).
   - Build **every** spawn room (initial, forward, and fallback) via `m.add_spawn_room(..., include_door=True, include_resupply=True, spawn_count=12, start_disabled=...)` so every spawn has a team-filtered sliding `func_door` (`spawnflags="32"`, `wait="-1"`) + `trigger_multiple` (`OnStartTouch` → `Open`, `OnEndTouchAll` → `Close`) + `filter_activator_tfteam`, visualizer, always-active `func_regenerate` (`StartDisabled="0"`), and 12+ slots for 12v12.
   - **Shared/flipping mid spawns (Valve `pl_upward` pattern)**: Never stack two `func_respawnroomvisualizer` brushes (one RED + one `StartDisabled="1"` BLU) in the same doorway! In TF2, `func_respawnroomvisualizer` ignores `StartDisabled` for `solid_to_enemies` collision, so a disabled BLU visualizer traps RED players inside their own spawn. Always use **one** `func_respawnroom` + **one** `func_respawnroomvisualizer` and send `SetTeam 3` to the `func_respawnroom` on CP capture.
   - **Setup timer unlock**: On `team_round_timer` `OnSetupFinished`, fire both `door_trigger -> Enable` AND `door -> Open` so BLU players pressed against the gate at `0:00` walk straight out without needing to back up and re-trigger.
   - Tune team respawn wave times on CP captures (`tf_gamerules` `SetBlueTeamRespawnWaveTime` / `SetRedTeamRespawnWaveTime`), just like `pl_frontier_final` and `pl_odyssey`.
   - Extend elevated forward spawn floors solidly down to `Z=0` and flush against adjacent plazas/cliffs so no edge cracks or dead pits form around or beneath the spawn building.
4. **Make the finale geometrically special — and pit-safe**:
   - Split the finale platform around a **real recessed bomb pit or receiving chamber** (not just curbs drawn on a flat slab!), with glowing pit lighting, an industrial crane/silo installation, sheltered BLU staging cover, and a contestable RED defender balcony.
   - Any recessed bomb pit deeper than `56 HU` without stairs out **must** include a lethal `trigger_hurt` (`damage="1000"`, `damagetype="32"`, `spawnflags="1"`) on the pit floor so non-explosive classes can never get trapped inside it.
5. **Color-code progression**:
   - Transition palettes deliberately from **BLU industrial** (`COALMINES/BLUE_WALL*`, cool concrete, harbor metal) → **Neutral sunlit quarry/canyon** (`NATURE/DIRTGROUND_CANYON`, limestone, timber) → **RED stronghold** (`COALMINES/RED_BEAM*`, `BRICK/WALL028`, `METAL/METALROOF005A`, amber indoor lighting).

---

## 4. Technical `tf2-forge` Payload Contracts

Use `MapBuilder.add_payload_system(...)` in `src/tf2_forge/maps/builder.py` rather than hand-wiring entities:

- **Cart choice**: `cart_style="lilchewchew"` builds Frontier's articulated 2-car train (`pl_train` engine + `pl_flatbed` riding car with 4 `trainwheel001.mdl` wheels and walkable 14-HU rear toe-rail + `tf_glow` BLU silhouette + dual golden `point_spotlight` headlights + `env_spark` rail sparks). `cart_style="bomb"` builds a compact stock bomb cart. Note: `lilchewchew_v3.mdl` uses `angles="0 0 0"` in VMF (its `idle` root bone aligns it along `+X` in-game even though its un-animated `.vvd` bind pose appears rotated 90° in static preview — do not rotate `pl_chewchew_body` away from `0 0 0`).
- **Start clearance**: For `cart_style="lilchewchew"`, `pl_flatbed_start` spawns `218 HU` behind `path_points[0]` (flatbed rear reaches `~332 HU` behind `path_points[0]`). Leave at least **`360 HU`** of clear track behind `path_points[0]` in front of BLU spawn!
- **90° curved steel rails**: Flat 90° corners whose incoming and outgoing segments are each `>= 120 HU` automatically snap to an exact `R = 100 HU` circular arc matching Valve's `models/props_mining/track_arc_90degree_128.mdl`! Avoid corners shorter than `160 HU` from adjacent ramps or turns.
- **Portal clearance**: Every gatehouse, tunnel, or overhead bridge spanning Lil' Chew Chew must have at least **`320 HU` width × `256 HU` height** clearance above the track floor.
- **Multi-CP wiring & rollback guards**: `add_payload_system` automatically chains `team_previouspoint_3_0`, `OnCapTeam2 -> pl_cap_area,SetControlPoint`, `team_train_watcher`, and Valve `pl_frontier_final`-spec articulated rollback guards (`pl_rollback_stop` + per-CP `filter_activator_name` for `pl_train` + `logic_branch` guards) so the cart never rolls backwards past the last capped checkpoint or start. Never disable a `path_track` behind a CP while `pl_flatbed` is still crossing it.

---

## 5. Verification & Visual Review Protocol

**Compile success proves geometry and assets — NOT traversal or gameplay.** Always verify across these stages:

0. **Pre-Compile 3D Preview & Pit Audit (`tf2-forge preview`)**:
   ```powershell
   .\.venv\Scripts\tf2-forge.exe preview maps/<pl_map>.py
   ```
   - Visually inspect tree/prop grounding, window alignment, outer rim corner seals, underpass ramp clearance, and zero dead `Z=0` pits before burning full TF2 compile/playtest time.
   - If the user placed pins in `build/preview/<pl_map>.notes.json`, inspect each pin directly in **Textured mode** from the user's saved viewpoint via `?textured=1&pin=<pin_id>` (or `?look=ex,ey,ez,tx,ty,tz`).

1. **Clean Build, Asset Audit & Fresh `.nav` Mesh**:
   ```powershell
   .\.venv\Scripts\tf2-forge.exe maps build maps/<pl_map>.py --profile fast --check-assets --json
   .\.venv\Scripts\tf2-forge.exe maps nav maps/<pl_map>.py --launch --force --json
   ```
   Require `ok: true`, `leak_points: []`, zero asset errors, `bsp_size_matches: true`, and verify zero `.nav` areas remain on unplayable cliff tops/roofs after any geometry or player-clip change.

2. **Live Spawn-Exit & Flank-Walk Proof (`tf2-forge player`)**:
   ```powershell
   # Verify real BLU and RED players spawn cleanly and can walk out of spawn (not stuck in walls/corners!)
   .\.venv\Scripts\tf2-forge.exe player test-spawn blu --json
   .\.venv\Scripts\tf2-forge.exe player test-spawn red --json

   # Walk a live player up a flank ramp or through a doorway to verify real traversal
   .\.venv\Scripts\tf2-forge.exe player walk --to -540 -100 160 --to -300 200 160 --json
   ```

3. **Automated Strict-Ride Capping Proof (`--camera chase --strict-ride`)**:
   ```powershell
   .\.venv\Scripts\tf2-forge.exe capture payload-run maps/<pl_map>.py --camera chase --strict-ride --timescale 3 --json
   ```
   Verify `reached_goal: true`, `progress_percent: 100.0`, all checkpoints in `checkpoints_reached`, and `bot_reteleports: 0` (proves BLU riders can genuinely cap from start to finale without stalling or falling off).

4. **Visual Inspection & Reference Comparison**:
   ```powershell
   # Broadcast cuts across every zone
   .\.venv\Scripts\tf2-forge.exe capture payload-run <map> --camera director --timescale 3 --json

   # 4-direction 60 FPS surround recordings (also works on stock Valve references like pl_frontier_final & pl_odyssey!)
   .\.venv\Scripts\tf2-forge.exe capture payload-run <map> --camera surround --timescale 3 --json
   ```
   - **Never accept invalid review captures**: Extract contact sheets (`ffmpeg ... tile=3x3`) and inspect them visually. Reject any capture stuck on a welcome screen, `info_observer_point`, or undercarriage view before claiming visual verification!
   - **Separate traversal acceptance from combat acceptance**: An uncontested capping run proves cart physics and triggers — full playability still requires live playtesting of flank ramps, eye-level sightlines, respawn walks, and contested defense holds.
