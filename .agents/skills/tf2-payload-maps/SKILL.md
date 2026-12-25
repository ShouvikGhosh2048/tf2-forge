---
name: tf2-payload-maps
description: >-
  Use when designing, upgrading, reviewing, or testing Team Fortress 2 Payload
  (`pl_*`) maps in tf2-forge. Encodes level-design principles learned from
  Valve's `pl_upward`, `pl_badwater`, `pl_frontier_final`, `pl_odyssey`, and
  `pl_swiftwater_final1`, including Valve spawn-walk ratios, displacement terrain,
  3D skyboxes, overlays, solid cover, lightmap color balance, sightline counterplay,
  and kinetic finale staging.
---

# tf2-payload-maps

Gold-standard design and engineering guide for building playable, visually compelling **Team Fortress 2 Payload (`pl_*`)** maps in `tf2-forge`.

Use this alongside `tf2-map-workflow` (which covers environment setup, asset lookup, compiled-BSP verification, clean builds, and `-hijack` reloads).

---

## 1. Macro Scale, Spatial Generosity & Vertical Rhythm

Study real Valve single-stage Payload maps before laying out coordinates (measured directly from compiled Valve `.bsp` files):

| Official Benchmark | Track HU | Z Span | Disps | Overlays | Props (Unique) | PVS Avg |
|---|---:|---:|---:|---:|---:|---:|
| `pl_upward` | 14,447 | 576 | 558 | 156+ | 1,095 (228) | 20.6% |
| `pl_badwater` | 11,791 | 262 | 739 | 156+ | 1,173 (214) | 19.0% |
| `pl_frontier_final` | 16,935 | 770 | 977 | 156+ | 1,322 (281) | 14.2% |
| `pl_odyssey` | 18,842 | 2,304 | 1,392 | 276 | 1,636 (327) | 23.0% |
| `pl_swiftwater_final1` | 15,258 | 255 | 798 | 156+ | 1,648 (294) | 12.9% |

*Official 5-map envelope*: Walkable space `1,045–1,766 HU²/HU`, single-lane track `11–45%`, `27–49%` off-track (`>512 HU`), `2–20%` below track (`>80 HU`), `40–60%` axis-aligned track, `3,256–4,138` solid brushes, p95 PVS `20.6–45.7%`, largest compiled area holds `15–57%` of clusters. Note: distinguish **raw BSP `sprp` counts** (including 3D skybox props) from **playable-region-filtered counts** when benchmarking!

- **Target scale & macro-layout**: **11,500–17,000 HU** total track length organized around **one dominant landform** with a distinct macro-plan (do NOT stamp the same bottom-left → 90° serpentine → right-hand layout onto every map!). Allow **at most ONE rectangular gate-over-rail checkpoint per map** — place CPs on curves, open quays, plazas, beside buildings, or inside split-level halls.
- **Architectural evidence of diagonal replanning**: Diagonal track segments (`20°–45°`) MUST be echoed in **occupied building footprints, flanking routes, rooflines, and terrain** — not just a slanted track pasted inside a rectangular box perimeter!
- **Spatial playability targets (measured on walkable space)**:
  - **Walkable area per HU of track**: **`>= 1,050 HU²/HU`** (wide multi-lane arenas & flanking rooms, not narrow trench corridors!)
  - **Single-lane track**: **`<= 35–40%`** (give flanks real parallel width and separate destinations with their own health/ammo/high-ground reward!)
  - **Area `> 512 HU` off-track**: **`>= 25%`** (true side buildings, yards, upper galleries, and deep flanks)
  - **Area `> 80 HU` below track**: **`>= 5–10%`** (walkable gorges, lower dockside flanks, underpasses, and basins for Soldiers/Demos/Spies!)
  - **Axis-aligned track**: Target **`<= 60%`** strictly N/S/E/W (matching Valve's `40–60%`!) by planning **at least one major leg (`20°–45°` diagonal/curved)** off-axis! Do NOT leave `80–85%` of the track strictly N/S/E/W!
- **Checkpoint rhythm, grades & rail orientation**: `2,200–4,200 HU` per CP (`CP 1 >= 2,000 HU`), `max_speed=100.0` (50/70/90 HU/s), cart climbs `1:3–1:4` (`14°–18.4°`), **all pedestrian ramps `<= 1:2` (`<= 26.6°`)**, and `<= 78–82%` level track. Never paint 2D `CONCRETE_TRACK001` underneath 3D steel rails. Always verify actual **MDL rail-head orientation AND continuous steel coverage** (`track_straight_32.mdl` runs along local **+X**, whereas `64/128/256` run along local **+Y**; merge adjacent `< 16 HU` micro-segments so curves never leave steel gaps!).

---

## 2. Valve Spawn-Walk Timing & Setup Rules (CRITICAL GAMEPLAY CONTRACT!)

The #1 gameplay killer in custom Payload maps is **mistimed spawn handoffs** where BLU spawns closer to a contested CP than RED does, causing CP 2 or CP 3 to roll immediately before Engineers can set up!

- **RED vs BLU Walk Ratio Rule**: From **Stage 2 onward (CP 2, CP 3, CP 4)**, **RED's walking distance to the contested checkpoint MUST be `<= 0.60×` BLU's walking distance** (official Valve range: **`0.18–0.49×`**!).
- **Core Handoff Invariants**:
  1. **BLU must NEVER spawn ahead of or closer to the contested point than RED!**
  2. **A RED defending spawn retreats ONLY when the point it defends actually falls** (e.g., RED holds the mid/forward spawn through CP 2 or CP 3 until that point is captured, and BLU's forward spawn unlocks ONLY after capturing the checkpoint that makes it safe — never unlock a CP 3 BLU forward spawn on CP 2 while RED has already fallen back to CP 4!).
  3. **Setup time**: Set **`setup_length = 60`** (60–70s, matching Valve's 60–70s standard — NOT 30s!) so RED Engineers have time to walk to CP 1 and build Level 3 defenses.
  4. **Stage 1 Respawn Waves**: Set initial respawn wave times explicitly on round start via `logic_auto` -> `tf_gamerules` (`SetBlueTeamRespawnWaveTime`, `SetRedTeamRespawnWaveTime`), then update on each CP capture.
  5. **Require a Spawn-to-Checkpoint Walk Table** in your audit output showing `(BLU walk HU, RED walk HU, RED/BLU ratio)` for every CP stage (`CP 1..4`)!
- **Multi-Exit Properly Spaced Spawns**:
  - Replace `add_spawn_room`'s narrow doorway rows with 12 explicit `m.add_team_spawn(...)` slots on a **`>= 64–72 HU` grid** across the room floor (`>= 24 HU` hull clearance from all walls, lockers, and furniture!).
  - Give initial BLU and final RED spawns **`>= 2` independently screened sliding-door exits** sharing the same `respawnroomname`, each opening onto a **`>= 192 × 192 HU` continuous level exterior apron**.
  - On `team_round_timer` `OnSetupFinished`, fire `Enable` on door triggers AND `Open` on **all** initial BLU exit doors.
  - For shared flipping mid spawns (`pl_upward` pattern), use **one** `func_respawnroom` + **one** `func_respawnroomvisualizer` per doorway and send `SetTeam 3` + 1s RED eviction teleport on capture.

---

## 3. Sightlines, Counterplay & Ban on Freestanding Blank Baffles

**DO NOT enforce a blind 1,800-HU hard sightline ban by dropping blank freestanding walls in front of players!**
Empirical measurements of Valve's 5 official maps show **37–65% of standing positions see `> 1,800 HU`** (with maxima of `3,188–4,345 HU`)! Valve answers long sightlines with **tactical cover, elevation shifts, and flanking routes that threaten the Sniper**, NOT blank concrete slabs!

- **Ban freestanding sightline baffles**: Every sightline-breaking structure MUST be a real inhabited building (with windows, doors, and a walkable interior/flank), sculpted terrain, or purposeful industrial structure — NEVER a blank wall slab sitting in the middle of an approach!
- **Sightline target**: Allow **35–60% of positions to see `> 1,800 HU`** (max `~3,500–4,000 HU`), provided every long sightline has:
  1. Stopping cover near the cart every `400–800 HU`
  2. A genuine flank route (`160–320 HU` wide) that threatens whoever holds the sightline and forces defenders to **turn (`>= 60°–90°`)**
  3. Zero sightlines directly from spawn doors to the final objective.
- **Checkpoint Sign Visibility Rule (Verify Sign Exists FIRST + Multi-Ray Front-Face `>= 60%` over final `1,500 HU`)**:
  - Verify **every** checkpoint (`CP 1..4`) actually has an authored checkpoint sign BEFORE computing visibility!
  - Test **multiple front-face sample points (5-point face grid)** with approach direction & front-facing check (so mounting brackets at model center don't falsely mask signs, and back-facing signs don't falsely pass!) — each checkpoint's primary sign MUST be unobstructed over **`>= 60%` of the cart's final `1,500 HU` approach** (never hidden behind baffles, crane hooks, posts, boulders, or closed finale shutters!).
  - **Exact `sign_wood_cap001.mdl` MDL Skin Table**: `0 = A`, `1 = B`, `2 = C`, `3 = RED Cart`, `4 = BLU Cart`, `5 = BLU A`, `6 = BLU B`, `7 = BLU C` (`sign_wood_cap002` also defaults to `A` at `skin=0`). Verify compiled `sprp` skins directly!

---

## 4. Reserved Gameplay Exclusion Volumes & Solid Cover

Define and enforce exclusion volumes BEFORE adding decorative geometry or props:

1. **Swept Cart, Articulated Train & Rider Volume (`<= 8 HU` steps, triangle-level mesh check)**:
   - Test ALL clearance tiers against world brushes, `func_detail`, displacements (post-compile!), AND **rotated prop triangles** (solid AND `solid=0` — never vertex-only!) across **forward, centered, and rearward wheelbase pitch/orientation models**: physical train body (`124 HU` flatbed on `lilchewchew`), visible rotated cart mesh, standing rider (`+82 HU` above deck across center AND edges), `256×224` (`bomb`) / `320×256` (`lilchewchew`, `+360 HU` start tail) corridor, and curved-turn swing.
   - **Articulated `lilchewchew` Self-Intersection, Turn-Radius & Lateral Clearance Check**: Sweep locomotive and flatbed independently at their `218 HU` separation across every bend and grade reversal! Verify **zero engine-vs-flatbed rigid-body overlap on tight bends**, **zero flatbed deck/rear-step/engine-lip terrain contact across grade reversals**, **no single `path_track` turn `> 45°`** and **no tight hairpin `> 125°` within `<= 450 HU`**, and **`>= 136 HU` lateral clearance** from track centerline to any wall/stair/pillar/solid prop (**`>= 192 HU`** to any spawn wall or `func_respawnroomvisualizer` so players never get wedged between the moving cart and a spawn door!). Standard `bomb_cart.mdl` uses Valve's `angles="0 180 0"` and `origin.z = z0 + 32.0` (handled by `MapBuilder.add_payload_system`) so the nose faces `+X` and wheel bottoms rest cleanly on the rail heads (`±13.5 HU` rail gauge).
2. **Real Solid Cover (NO Fake Cover & NO Soft-Lock Traps!)**:
   - **Check `.phy` existence before relying on `solid=6`!** Models without a `.phy` file (e.g., `rock006*`, `wooden_barrier01`, `silo001`, `urban_crate001`, `small_substation1`, `mining_cart_supplies001`, `crane001`) remain **walk-through even with `solid=6`**! Use `solid=6` ONLY if a `.phy` exists (or pair with a solid clip brush / `solid=2` bounding-box collision)! Reserve `solid=0` strictly for foliage, overhead trim, thin railings, cables, and wall plaques.
   - **MANDATORY walk-only (`<= 18 HU` step) AND jump-assisted bidirectional reachability re-check after enabling collision!** Never drop a solid prop inside a spawn exit or flank (blocking walk-only traversal forces players to jump over obstacles just to exit spawn!) and keep `>= 64 HU` clear at every doorway (`>= 96 HU` door opening width!).
3. **Continuous-Surface Routes, Landings & Aprons**:
   - Sweep a `48 × 48 × 82 HU` player hull continuously through every lane, flank, catwalk, ramp (`<= 1:2` / `26.6°`), `>= 128 × 128 HU` continuous-floor top & bottom landings, and `>= 192 × 192 HU` exterior spawn aprons.
   - Zero props floating `> 10 HU` above support surfaces; zero wall-mounted props (`fire_extinguisher`, `chalkboard01`, `sign_wood_cap001`, `sign_gameplay*`) floating `> 14 HU` off a solid wall or sticking perpendicular into resupply lockers (verify actual MDL axes: e.g., `chalkboard01.mdl` spans local `X=[-65.6,+65.6], Y=[-6.6,+6.6]` with front face `+Y`); zero pickups or playable props embedded in visible solid meshes.
   - **Zero Z-Fighting & Zero Skybox/Cliff Gaps**: Never overlap spawn-room or building floor slabs at the exact same Z as an underlying ground/foundation slab (carve, recess `>= 16 HU`, or omit the duplicate floor); recess horizontal feathered displacement bases `-2..-4 HU` beneath solid ground borders so edges never flicker; keep opaque rock/masonry backing (never `TOOLS/TOOLSNODRAW`) behind vertical cliff displacements so perimeter edges can never open gaps to the void.

---

## 5. Valve Production Layers (Displacements, Overlays, 3D Skybox, Lighting & Climate)

`MapBuilder` now natively supports all core Valve production layers — use ALL of them on every full-length map:

| Production Layer | Target | Exact `MapBuilder` API |
|---|---|---|
| **Displacement Terrain** | **>= 10% of visible surface**, **<= 25% of visible cliffs as flat brushes**, `>= 50%` on playable ground, **`< 0.1 HU` world-space edge mismatch** on BOTH horizontal AND vertical compiled seams, `< 10%` buried, real `24–128 HU` relief! | `m.add_displacement_sheet(mins, maxs, material, nx=3, ny=3, face="top"|"north"|"south"|"east"|"west", height_fn=..., alpha_fn=..., feather_edges=True, power=3)` (always verify compiled world-space seams!) |
| **Overlays (`info_overlay`)** | Every overlay **upright** (`StartV=1, EndV=0`, right-handed `basis_u`) and **`>= 60%` single-plane polygon-union covered** (`0` dead, `0` multi-plane spanning!) | `m.add_overlay(material, origin, basis_u=..., basis_v=..., basis_normal=..., half_u=..., half_v=..., strict=True)` (`strict=True` enforces `>= 60%` coplanar coverage!) |
| **3D Skybox (`sky_camera`)** | Visible from **`>= 30%` of standing positions (never regress vs prior loop!)**, craggy `add_skybox_ridge` silhouettes (`texture_scale=0.0625`), all skybox props snapped to ground! | `m.add_3d_skybox(camera_origin=(0, 0, -4096), scale=16, fog_color=...)` + `m.add_skybox_ridge(..., seed=...)` |
| **Detail Ground Sprites** | Match `detailvbsp` to biome (`detail_trainyard.vbsp` for forest grass, `detail_2fort.vbsp` for desert/badlands) | `MapBuilder(skyname=..., detailvbsp="detail_trainyard.vbsp", detailmaterial="detail/detailsprites_trainyard")` |
| **HDR Tonemap Controller** | 1 per map | `m.add_tonemap_controller(origin, auto_exposure_min=0.75, auto_exposure_max=1.35, bloom_scale=0.35)` |
| **Ropes & Light Glows** | `15–40` cables + `15–35` lamp halos | `m.add_rope(start, end, slack=96)` & `m.add_light_glow(origin, color=..., scale=0.35)` |
| **Static Prop Lighting (`.vhv`)** | Automatic in `--profile final` | `vrad -both -final -StaticPropLighting -StaticPropPolys -TextureShadows` |
| **Phase-Continuous Oblique Prisms** | Zero seam stretch on angled architecture/buttresses | `u_shift = (u_accum - dot_start / texture_scale) % 1024.0` |

### Lighting, Color-Temperature, Luminance & Climate Discipline
- **Floor Lightmap Color & Luminance Balance**:
  - Keep every checkpoint leg's **Red/Blue ratio in `0.7–1.7`** (never swing a leg by more than `0.4` in one pass — avoid over-correction!) AND **mean floor luminance in `0.3–2.0`** (NEVER flood a finale into a `3.8+` white-out OR over-cool a molten foundry below `0.8`!).
  - Preserve a **stated color identity for each finale** (e.g., Foundry warm molten `1.2–1.6` from local pools; Glacier cool cyan core `0.7–1.0`; Canyon balanced Spytech `1.0–1.5` at `<= 1.5` luminance; Harbor coastal teal + warm dock lights `1.1–1.5`; Granary warm stone + hydro emerald `1.1–1.5`).
- **Climate & Material Discipline**:
  - Match rock, ground, and sun color to the biome! Never use warm orange desert rock (`rockwall004`/`006`) in arctic snow or coastal harbor zones; never use corrugated roof metal as walkable flooring!
  - Cap any two rock textures at **`<= 25%`** of visible surfaces (break up terrain with `WorldVertexTransition` displacement blends, timber retaining walls, brick, painted metal, and overlays).
  - Transition **team territory materials** visibly from **BLU industrial** (blue corrugated walls, concrete, cool steel) → **Neutral mid-zone** → **RED stronghold** (warm red wood/brick/trim, amber interiors).
- **Valve-Spec Fog**: Start fog close (`fogstart=0–250`, `fogend=6000–9500`, `fogmaxdensity=0.85–1.0`) matching the skybox horizon so depth separation reads clearly across arenas!
- **Visibility & Area Partitioning (NO Pop-In!)**: Remember **VVIS treats `func_areaportal`s as open** — solid world walls reduce VVIS PVS, while `func_areaportal`s cull runtime rendering between sealed areas. **NEVER** drop interior `TOOLS/TOOLSSKYBOX` VIS curtains down to playable heights (`z_min < 850`) and **NEVER** place `func_areaportal`s across open outdoor gateways/sky curtains (that causes skybox slicing / seeing outside AND violent outdoor mesh pop-in!). Keep `TOOLSSKYBOX` strictly on the outer map shell/roof, and place `func_areaportal`s **ONLY inside doorways of fully enclosed opaque indoor rooms/tunnels** (4 solid walls + solid roof). Track **PVS cluster concentration separately from visible triangle workload**: split the map into **`>= 3` large areas** (no single area holding `85–90%+` of clusters; Valve is `15–57%`), keep **PVS mean `< 25%` and p95 `< 45%`** using occupied world-brush buildings/terrain (never blank baffles!), and ensure **zero dead areaportals** compile to nothing!

---

## 6. Distinctive Kinetic Checkpoints & Finale Staging

Intermediate checkpoints (CP 1–3) should feel kinetically rewarding rather than merely opening a door: pair gate openings with a **signal beacon swap** (RED/amber -> BLU `env_sprite`/`light`/`point_spotlight`), temporary **`env_steam` / `env_spark` machinery bursts**, a verified **`ambient_generic` klaxon/horn**, or visible moving shutters/conveyors/antennas.

Every map's finale must be architecturally unique and unmistakable even with sound muted:
1. **Approach visibility**: The destination centerpiece and its kinetic mechanism are readable from the final bend and framed cleanly by the finale `info_observer_point` (and welcome camera has clear LOS to its landmark/CP!).
2. **Integrated `func_movelinear` architecture**: Movers MUST sit recessed inside real walls/machinery bays (never freestanding slabs!), NEVER cover a checkpoint sign when open, and NEVER clip curbs, ramps, or the cart!
3. **Complete Travel Before `CaptureCurrentCP` (NOT Just `RoundWin`!)**:
   - **CRITICAL TRAP**: `team_control_point_master` wins the round IMMEDIATELY when `CaptureCurrentCP` fires on the final checkpoint! Delaying only `RoundWin` does NOTHING if `CaptureCurrentCP` still fires at `0.0s`!
   - Delay **`CaptureCurrentCP`** by **`0.6–1.0s`** (<= `1.0s`, while firing `round_timer -> Pause` at `0.0s` so BLU can never lose to timeout during the climax!) and pace `func_movelinear` speed/distance so movers complete **`>= 70%` of their travel BEFORE `CaptureCurrentCP`** fires, paired with `0.0–0.15s` open-air `env_explosion`, `env_shake`, `env_steam`, surge light, and klaxon!

---

## 7. Technical `tf2-forge` Payload Contracts & Verification

Use `MapBuilder.add_payload_system(..., setup_length=60)` in `src/tf2_forge/maps/builder.py` for core cart/checkpoint/rollback wiring, then execute ALL 5 mandatory verification stages in `tf2-map-workflow/SKILL.md` (compiled-BSP spawn-walk table, walkable-space & lane-count metrics, triangle-level cart/rider & solid-cover checks, sign-visibility >= 60%, `vbsp.log` zero-"outside the map" & zero-dead-areaportal audit, lit render verification, and sequential live TF2 acceptance + `buildcubemaps`).
