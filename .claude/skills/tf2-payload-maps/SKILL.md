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
2. **Never expose more than 1 checkpoint ahead.** Insert substantial rock spines, angled building wings, or 90° turns between zones. Audit straight stretches at standing eye height (`Z + 68 HU`); a straight `1,800+ HU` bridge or road creates an oppressive sniper sightline unless interrupted by arches, cover, or elevation changes.
3. **Never build flat vertical rock boxes.** When building cliffs from brushes, recess each upper tier inward (`>= 96 HU`) so a real mid-height ledge exists, vary crest heights locally, and blend seams with clustered `models/props_mining/rock001/003/005.mdl` and `models/props_foliage/tree_pine*.mdl` props.
4. **Make buildings part of the level fabric.** Avoid standalone 4-wall sheds stranded on open slabs. Use pitched/gabled roofs (`add_ramp` wedge pairs), overhangs, recessed doorways, awnings (`models/props_trainyard/awning001.mdl`), windows (`models/props_2fort/window004.mdl`), chimneys, handrails (`models/props_trainyard/handrail128.mdl`), and warm indoor point lights (`255 215 155 320–420`) contrasting against cool outdoor sky ambient.

---

## 3. Chokepoints, Flanks, Spawn Flow & Finales

Specify every checkpoint as a real TF2 combat problem:

1. **True 3-lane chokepoints**:
   - **Main Cart Lane**: Framed by an architectural gatehouse, truss bridge, or tunnel portal.
   - **Tactical Flank Route**: Must change the defender's facing or emerge from a *different angle* — a parallel ramp 250 HU beside the main ramp that defenders can cover from the same spot is not a real flank.
   - **Contestable High Ground**: Accessible to *both* teams via readable full-width ramps/stairs, with cover that limits long cross-arena sightlines.
2. **Validate route topology from geometry (never trust comments!)**:
   - Never embed a flank ramp inside a solid platform box — split the platform cleanly around every stairwell/recess so players have unobstructed clearance and a full-width top landing.
   - Verify headroom (`>= 128 HU` for players, `>= 256 HU` for Lil' Chew Chew) and walking clearance (`>= 128 HU` doorways/hallways) at every transition.
3. **Plan spawn progression with the track**:
   - On maps longer than ~5,000 HU, a single static BLU spawn at start and RED spawn at finale creates overly long late-BLU and early-RED reinforcement walks. Design forward spawn rooms (or short-cut doors unlocked by checkpoint `OnCapTeam2`) and measure spawn-to-front travel time per CP.
4. **Make the finale geometrically special**:
   - Split the finale platform around a **real recessed bomb pit or receiving chamber** (not just curbs drawn on a flat slab!), with glowing pit lighting, an industrial crane/furnace installation, sheltered BLU staging cover, and a contestable RED defender balcony.
5. **Color-code progression**:
   - Transition palettes deliberately from **BLU industrial** (`COALMINES/BLUE_WALL*`, cool concrete, harbor metal) → **Neutral sunlit quarry/canyon** (`NATURE/DIRTGROUND_CANYON`, limestone, timber) → **RED stronghold** (`COALMINES/RED_BEAM*`, `BRICK/WALL028`, `METAL/METALROOF005A`, amber indoor lighting).

---

## 4. Technical `tf2-forge` Payload Contracts

Use `MapBuilder.add_payload_system(...)` in `src/tf2_forge/maps/builder.py` rather than hand-wiring entities:

- **Cart choice**: `cart_style="lilchewchew"` builds Frontier's articulated 2-car train (`pl_train` engine + `pl_flatbed` riding car with 4 `trainwheel001.mdl` wheels and walkable 14-HU rear toe-rail + `tf_glow` BLU silhouette + dual golden `point_spotlight` headlights + `env_spark` rail sparks). `cart_style="bomb"` builds a compact stock bomb cart.
- **Start clearance**: For `cart_style="lilchewchew"`, `pl_flatbed_start` spawns `218 HU` behind `path_points[0]` (flatbed rear reaches `~332 HU` behind `path_points[0]`). Leave at least **`360 HU`** of clear track behind `path_points[0]` in front of BLU spawn!
- **90° curved steel rails**: Flat 90° corners whose incoming and outgoing segments are each `>= 120 HU` automatically snap to an exact `R = 100 HU` circular arc matching Valve's `models/props_mining/track_arc_90degree_128.mdl`! Avoid corners shorter than `160 HU` from adjacent ramps or turns.
- **Portal clearance**: Every gatehouse, tunnel, or overhead bridge spanning Lil' Chew Chew must have at least **`320 HU` width × `256 HU` height** clearance above the track floor.
- **Multi-CP wiring**: `add_payload_system` automatically chains `team_previouspoint_3_0` and `OnCapTeam2 -> pl_cap_area,SetControlPoint` across 1–8 checkpoints and links `team_train_watcher`. Never disable a `path_track` behind a CP while `pl_flatbed` is still crossing it.

---

## 5. Verification & Visual Review Protocol

**Compile success proves geometry and assets — NOT traversal or gameplay.** Always verify in three stages:

1. **Clean Build & Asset Audit**:
   ```powershell
   .\.venv\Scripts\tf2-forge.exe maps build maps/<pl_map>.py --profile fast --check-assets --json
   ```
   Require `ok: true`, `leak_points: []`, and zero asset errors.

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

3. **Visual Inspection & Reference Comparison**:
   ```powershell
   # Broadcast cuts across every zone
   .\.venv\Scripts\tf2-forge.exe capture payload-run <map> --camera director --timescale 3 --json

   # 4-direction 60 FPS surround recordings (also works on stock Valve references like pl_frontier_final & pl_odyssey!)
   .\.venv\Scripts\tf2-forge.exe capture payload-run <map> --camera surround --timescale 3 --json
   ```
   - **Never accept invalid review captures**: Extract contact sheets (`ffmpeg ... tile=3x3`) and inspect them visually. Reject any capture stuck on a welcome screen, `info_observer_point`, or undercarriage view before claiming visual verification!
   - **Separate traversal acceptance from combat acceptance**: An uncontested capping run proves cart physics and triggers — full playability still requires live playtesting of flank ramps, eye-level sightlines, respawn walks, and contested defense holds.
