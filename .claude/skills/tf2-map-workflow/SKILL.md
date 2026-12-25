---
name: tf2-map-workflow
description: >-
  Use when creating, editing, validating, debugging, compiling, or reloading a
  Team Fortress 2 map in tf2-forge.
---

# tf2-map-workflow

End-to-end runbook for authoring, auditing, compiling, visually inspecting, and verifying TF2 maps in `tf2-forge`.

## 1. Check Environment & References

If `.venv` is missing, set up editable install first:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
```

Verify TF2 and compiler paths:

```powershell
.\.venv\Scripts\tf2-forge.exe env --json
```

Inspect starter references before writing a new map:
- Minimal room: `maps/forge_sandbox.py`
- KOTH + spawns + resupply showcase: `maps/koth_forge_arena.py`
- Full Payload references: `maps/pl_frontier_odyssey.py`, `maps/pl_pinecrest_sluice.py`

## 2. Pick Verified Assets First

Never invent material, skybox, sound, overlay, or prop paths from memory. Query your local TF2 catalog:

```powershell
# Pull a verified style palette from any Valve map (e.g. pl_upward, pl_badwater, pl_swiftwater_final1)
.\.venv\Scripts\tf2-forge.exe assets from-map pl_upward --json

# Search materials, overlays, blend textures, models, and inspect Hammer-unit hull bounds BEFORE placing
.\.venv\Scripts\tf2-forge.exe assets search "overlays/" --kind material --limit 20 --json
.\.venv\Scripts\tf2-forge.exe assets search "blend" --kind material --limit 20 --json
.\.venv\Scripts\tf2-forge.exe assets info models/props_2fort/miningcrate001.mdl --json
```

Critical asset & placement rules:
- **Hard props at gameplay height MUST have real collision (verify `.phy`!)**: Never assume `solid=6` makes a prop solid — models without a `.phy` file (`rock006*`, `wooden_barrier01`, `silo001`, `urban_crate001`, `small_substation1`, `mining_cart_supplies001`, `crane001`) are STILL walk-through with `solid=6`! Use `solid=6` only when `.phy` exists (otherwise use `solid=2` bounding-box collision or a clip brush), AND **always rerun forward + return reachability** after enabling collision so a newly solid prop never soft-locks a flank or pinches a doorway below `96 HU`!
- **Check true rotated mesh bounds & scale against an 82-HU player**: Never place 3D-skybox-scale scenery inside playable bounds (put 1/16-scale distant landmarks inside `m.add_3d_skybox(...)` instead!).
- **Verify `$staticprop` compatibility**: Non-static models placed as `prop_static` are silently dropped by `vbsp.exe`. Use `prop_dynamic` for non-static models and fail any build with dropped props or `"outside the map"` in `vbsp.log`.
- **Verify ground contact (`<= 10 HU` gap) & skybox headroom**: Every ground prop must sit flush on a real surface (zero floating trees, signs, poles, or machinery!). Prefer real-trunk trees (`tree01.mdl`, `tree02.mdl`, `tree_pine_small*.mdl`).
- **Audio hygiene**: Validate `env_soundscape` names against `scripts/soundscapes_manifest.txt`, WAVs against VPKs, and **never set `spawnflags` bit `16` (Start Silent) on continuous loops**. Prefer `env_soundscape` over non-looping outdoor WAVs.
- **Exact `sign_wood_cap001.mdl` skins**: `0=A, 1=B, 2=C, 3=RED cart, 4=BLU cart, 5=BLU A, 6=BLU B, 7=BLU C` (`sign_wood_cap002` also defaults to `A` at `skin=0`).

## 3. Author the Map Script

Create `maps/<name>.py` exporting `def build() -> VMFMap:` with no import side effects:

- Define **Reserved Gameplay Exclusion Volumes** first (cart/rider corridor, walkable multi-lane space, ramps/landings, spawn slots + `192 × 192` exterior door aprons, pickups, observer cameras).
- Seal playable space with `m.add_skybox_shell(...)` and surround the horizon with `m.add_3d_skybox(...)` + `m.add_skybox_ridge(...)` (sculpted 1/16-scale displacement mountains/mesas visible from `>= 30%` of standing positions — NO flat-topped box silhouettes and all skybox props snapped flush to ground!).
- Sculpt natural exterior terrain IN PLAY (`>= 50%` on playable ground, `>= 60%` sewn shared edges, `>= 10%` visible surface, `24–128 HU` relief, `< 30%` buried!) using `m.add_displacement_sheet(...)` / `m.add_displacement_patch(...)`, layer upright overlays with `m.add_overlay(..., strict=True)` (`0` dead overlays, `>= 60%` face coverage!), add `m.add_tonemap_controller(...)`, `m.add_rope(...)`, and `m.add_light_glow(...)`.
- For oblique architectural prisms, use **phase-continuous edge-aligned tangent UVs** (`u_shift = (u_accum - dot_start / scale) % 1024.0`), and group small trim/trusses/stairs into `func_detail`.
- Configure **Valve-spec spawn progression** (`setup_length=60`, Stage 1 respawn waves set via `logic_auto`, `RED walk <= 0.60× BLU walk` from Stage 2 onward, `>= 64–72 HU` spawn grid clear of lockers/furniture, `>= 2` screened exits on initial BLU & final RED).
- Balance **lightmap color temperature** (`0.7–1.7` floor red/blue ratio per leg) and close-start **Valve fog** (`fogstart=0–250`, `fogmaxdensity=0.85–1.0`).

## 4. Five-Stage Mandatory Verification & Audit Protocol

**Do NOT declare a map ready from `maps build` returning `ok: true` alone.** Run all stages against the **compiled `.bsp`**.

### Hard Build-Failure Gates (Fail Immediately If Any Trigger!)
1. **Any `"outside the map"` warning or `$staticprop` rejection in `vbsp.log`** (zero dropped props!).
2. **Any `func_areaportal` compiling to nothing**, any **outdoor/unenclosed `func_areaportal`** or **interior low-Z `TOOLS/TOOLSSKYBOX` VIS curtain (`z_min < 850`)** (causes Source mesh pop-in and skybox holes!), or any VRAD degenerate face.
3. **Any coplanar brush-vs-brush or displacement-vs-solid Z-fighting** (e.g., spawn/building floors overlapping ground slabs at the same Z, or feathered displacement borders coplanar with solid floors) OR any **`TOOLS/TOOLSNODRAW` cliff backing gap** exposing the void behind vertical cliff displacements.
4. **Any misoriented rail prop, sharp cart hairpin (`> 45°` single turn or `> 125°` within `<= 450 HU`), tight cart/spawn pinch (`< 136 HU` to walls/props or `< 192 HU` to spawn walls/visualizers), or vertical/horizontal displacement seam tear (`> 0.1 HU`)**: Verify every 3D rail prop's real MDL longitudinal axis (`track_straight_32` = local `+X`, `64/128/256` = local `+Y`) against its track tangent AND reconstruct compiled BSP displacement vertices to confirm `< 0.1 HU` separation on all paired interior seams!
4. **Any walk-in soft-lock pit or one-way trap (MANDATORY 3-Phase 8-HU Pit Gate!)**: Flood the compiled BSP walkable space with a `48 × 48 × 82 HU` hull across **at least three 8-HU grid phases (offsets `0, 2, 4`)** separating **walk-only (`<= 18 HU` step)** from jump-assisted reachability; distinguish stranded ledges with lethal escape from fully sealed soft locks and **reject ANY reachable non-lethal pocket or spawn-exit walk-only blockage**!
5. **Any cart / articulated-train / standing-rider contact (`<= 8 HU` sweep across forward/centered/rearward wheelbase models)**: Categorize contacts by physical hull, render mesh, standing rider (`+82 HU` across deck), engine-vs-flatbed bend overlap, grade-reversal deck/step/lip contact, and combat corridor — reject any solid/mesh/rider collision or rigid-body train overlap!
6. **Any gameplay-height hard cover prop lacking real collision** (check `.phy` for `solid=6` or use `solid=2`/clip brush!) OR any doorway `< 96 HU`!
7. **Any prop floating `> 10 HU` (floor) or `> 14 HU` off a solid wall (wall-mounted signs/extinguishers/boards)**, any wall board intersecting a resupply locker, or any playable prop deeply embedded inside visible solid geometry (including 3D skybox props — remember `16×` apparent scale!).
8. **Any dead/unbound, multi-plane spanning, sloped-normal-mismatched, `< 60%` compiled clipped-polygon covered, or upside-down `info_overlay`** (`strict=True` enforces upright `StartV=1, EndV=0`, right-handed `basis_u`, near-parallel normal `dot >= 0.985`, single-plane binding, and `>= 60%` true clipped-polygon union coverage — including explicit `target_sides`!).
9. **Any Stage 2–4 checkpoint where `RED walk / BLU walk > 0.60`** (backwards spawn handoff!).
10. **Any missing CP sign OR multi-ray front-face CP sign visibility `< 60%` of final `1,500 HU`** (with verified `sprp` skin family!), or welcome/observer camera obstructed on multi-ray framing!
11. **Any finale firing `CaptureCurrentCP` at `0.0s` before movers finish `>= 70%` of travel** (delay `CaptureCurrentCP` by `0.6–1.0s` while pausing `round_timer`!), or any leg with **floor luminance outside `0.3–2.0`** or **R/B outside `0.7–1.7`** (limit R/B adjustments to `<= 0.4` per pass to prevent over-correction)!
12. **Any layout exceeding `60%` strictly axis-aligned (N/S/E/W) track**, **visible terrain `< 10%` of view**, **flat brush cliffs `> 25%` of visible cliffs**, **3D skybox visible from `< 30%` of positions**, or **PVS mean `>= 25%` / p95 `>= 45%`**!

### Stage 1 — Reproducible Machine-Readable Compiled-BSP Acceptance Report
Run an executable audit against the **compiled `.bsp`** outputting a machine-readable report with **published sampling definitions** (exact denominator, nearest-track metric, height reference, walk-only vs jump-assisted step limits, lightmap luxel selection, and sign-ray criteria) containing:
- **Build provenance**: BSP SHA-256 hash and compilation profile (`final`).
- **Rail & displacement integrity**: Rail-model orientation violations, continuous steel-head coverage (zero micro-segment gaps!), unsupported intervals (`> 10 HU`), and per-edge compiled displacement mismatch coordinates (horizontal + vertical, `< 0.1 HU`).
- **3-Phase 8-HU Pit Gate & prop hulls**: Pit components across `offsets 0, 2, 4` using actual `.phy` collision hulls where available (separating **walk-only `<= 18 HU` step** from jump-assisted reachability, and distinguishing stranded ledges with lethal escape from sealed soft locks), plus grounding (`<= 10 HU`), doorway widths (`>= 96 HU`), ramps (`<= 1:2`), landings (`>= 128×128`), and `>= 192×192` spawn aprons.
- **Categorized multi-wheelbase cart & articulated-train sweeps (`<= 8 HU`)**: Forward, centered, and rearward wheelbase models across physical hull, render mesh, standing rider (`+82 HU` center + edge), engine-vs-flatbed bend self-intersection, grade-reversal deck/step/lip clearance, and combat corridor.
- **Per-stage walk-only spawn graph**: Team-specific access-restricted `(BLU walk HU, RED walk HU, RED/BLU ratio)` for CP 1–4 (`RED/BLU <= 0.60` from CP 2 onward, EVERY spawn slot walk-reachable with `<= 18 HU` step!), plus walkable space (`>= 1,050 HU²/HU`), off-track (`>= 25%`), and below-track (`>= 5–10%`).
- **Compiled overlay, sign & finale timing**: Compiled polygon-union coverage (`>= 60%`) & plane count (`== 1`), 5-point front-face CP sign visibility (`>= 60%` over last `1,500 HU` AND individual ray clearance!) + `sprp` skin check, timed mover completion including delayed activation, and multi-ray observer camera clearance/framing.
- **PVS, lightmaps & cubemaps**: PVS mean (`< 25%`), p95 (`< 45%`), largest-area cluster concentration, visible-face workload, per-leg HDR/LDR floor R/B + Rec.709 luminance definition, and default/localized cubemap packing status (note: skin-aware, lightmapped preview or direct TF2 screenshots are required for final visual acceptance!).

### Stage 2 — Compiled-BSP Multi-Angle & Lit Visual Evidence
Export from the **compiled `.bsp`** WITH full 3D prop meshes and textures:

```powershell
.\.venv\Scripts\tf2-forge.exe preview build/<name>/<name>.bsp --export build/preview/<name>.html --json
```

Convert Source `info_observer_point` `angles="pitch yaw roll"` with `preview_yaw = source_yaw`, `preview_pitch = -source_pitch` (or use `?look=EX,EY,EZ,TX,TY,TZ`). Inspect **lit appearance / lightmap color balance** (floor red/blue ratio `0.7–1.7`, zero orange wash, climate-accurate rock/light contrast) plus isometric, welcome, every CP approach/hold, and finale mover open/closed states — never score lighting from unlit shaded views alone!

### Stage 3 — Compiler Log, Retention, Audio & Production-Layer Audit
Inspect `vbsp.log`, `vvis.log`, `vrad.log`, and compiled BSP lumps:
- Verify `0` dropped static props (`sprp` == authored), `0` `"outside the map"` warnings, `0` dead `func_areaportal`s, `0` VRAD degenerate faces.
- Verify compiled **displacements `> 0`**, **overlays `> 0`**, **3D `sky_camera` present**, **`env_tonemap_controller` present**, and **`.vhv` static prop vertex lighting packed in BSP Lump 40**!
- Verify `env_soundscape` names against `scripts/soundscapes_manifest.txt` and zero un-triggered Start-Silent (`spawnflags & 16`) ambient loops.

### Stage 4 — Production Compile (`--profile final`) & Area/PVS Grading
Compile with full PortalFlow VVIS and HDR+LDR+StaticPropLighting VRAD:

```powershell
.\.venv\Scripts\tf2-forge.exe maps build maps/<name>.py --profile final --check-assets --timeout 300 --json
```

Remember: **VVIS treats `func_areaportal`s as open** — solid world mass controls VVIS PVS while `func_areaportal`s cull runtime rendering between sealed areas. Report:
- **Compiled visible areas**: Split the map into **`>= 3` major areas** (avoid 1 area holding `> 75–90%` of clusters!).
- **Decoded PVS mean, p95 (`< 45–50%` target), and average visible world triangles**.

### Stage 5 — Live TF2 Gameplay Acceptance, `buildcubemaps` & Video Recording (Sequential Only!)
Never launch TF2 in parallel across multiple subagents! **CRITICAL PROVENANCE RULE**: passing a `.py` map script to `tf2-forge play` or `capture payload-run` triggers a `profile="fast"` recompile, discarding your `--profile final` VRAD lighting and cubemaps! Always install the audited **`build/<name>/<name>.bsp`** directly, then pass the **installed map name `<name>`** to `maps nav` and `capture payload-run`:
1. Install & load the compiled `--profile final` BSP: `tf2-forge play build/<name>/<name>.bsp --cheats --json`.
2. Run `buildcubemaps` in TF2 (`sv_cheats 1; mat_specular 0; buildcubemaps; mat_specular 1`) when skybox default cubemaps failed so reflective metal/water renders cleanly (no magenta checkerboards!).
3. Regenerate `.nav` for the installed map name: `tf2-forge maps nav <name> --launch --force --json`.
4. Verify 60–70s setup & both initial BLU exits, every forward/shared spawn handoff & walk ratio, both final RED exits, and walking routes (`tf2-forge player test-spawn` / `player walk`).
5. Run strict-ride Payload capping proof FIRST (`tf2-forge capture payload-run <name> --camera chase --strict-ride --timescale 3 --max-duration 180 --out build/captures/<name>_strict.mp4 --json`) verifying `reached_goal: true`, `progress_percent: 100.0`, all 4 CPs reached, `bot_reteleports: 0`, and visible kinetic finale + victory + round reset.
6. Record final showcase video (`tf2-forge capture payload-run <name> --camera director --strict-ride --timescale 2 --fps 60 --max-duration 180 --out build/captures/<name>_showcase.mp4 --json`), inspect contact sheets visually, and deliver.
