---
name: tf2-map-workflow
description: >-
  Use when creating, editing, validating, debugging, compiling, or reloading a
  Team Fortress 2 map in tf2-forge.
---

# tf2-map-workflow

End-to-end runbook for authoring, diagnosing, compiling, and verifying TF2 maps in `tf2-forge`.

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

Inspect the starter references before writing a new map:
- Minimal room: `maps/forge_sandbox.py`
- KOTH + spawns + resupply showcase: `maps/koth_forge_arena.py`
- 3-point Payload (Lil' Chew Chew, climbs, viaduct, tunnel, shared flipping mid spawn): `maps/pl_frontier_odyssey.py`

## 2. Pick Verified Assets First

Never invent material, skybox, or prop paths from memory. Query your local TF2 catalog — or pull a full verified theme palette (skybox, sun lighting, `LightmappedGeneric` brush materials, static props) directly from any existing TF2 map:

```powershell
# Pull a verified style palette from any Valve map (e.g. pl_upward, ctf_2fort, koth_suijin)
.\.venv\Scripts\tf2-forge.exe assets from-map pl_upward --json

# Find materials (pass Hammer shorthand like `CONCRETE/CONCRETEFLOOR002` in scripts)
.\.venv\Scripts\tf2-forge.exe assets search "concrete floor" --kind material --limit 10 --json

# Find skyboxes (drop the `up.vmt` suffix and `materials/skybox/` prefix for `skyname=`)
.\.venv\Scripts\tf2-forge.exe assets search "materials/skybox/*up.vmt" --kind material --limit 10 --json

# Find models and check Hammer-unit bounding boxes (`hull_min`/`hull_max`/`hull_size_hu`) BEFORE placing them
.\.venv\Scripts\tf2-forge.exe assets search "2fort crate" --kind model --limit 10 --json
.\.venv\Scripts\tf2-forge.exe assets info models/props_2fort/miningcrate001.mdl --json
```

Prop-placement rules learned from live visual audits:
- **Check `hull_min.z` and full `hull_size_hu` before placing props:** Never guess a prop's origin or footprint. Watch out for 3D-skybox-scale props (e.g. `blast_furnace001.mdl` is `1,208 × 1,251 HU` and pierces outer walls/skyboxes — prefer playable-scale landmarks like `loading_tower.mdl` or `silo001.mdl` verified to stay inside playable bounds) and oversized shields like `sniper_fence01.mdl` (`192 × 192 HU` 2Fort roof bunker shield — use `models/props_trainyard/handrail128.mdl` with `solid=0` for low roof/catwalk railings).
- **Use real-trunk trees on flat brush plateaus:** `tree_pine01.mdl` has `hull_min.z = -24.5` with trunkless branches down to the ground (meant for sloped displacements), which looks buried underground on flat mesas. Prefer real-trunk trees (`tree01.mdl`, `tree02.mdl`, `tree_pine_huge.mdl`, `tree_pine_small.mdl`, all `hull_min.z ≈ 0`) grounded cleanly at `Z = plateau_top` with XY margin inside cliff edges.
- **Anchor overhead structures & keep facade props clear of doorways:** Never leave overhead conveyors, pipes, or bridges floating in midair — anchor ends into solid walls/cliffs and rest spans on steel support columns (`METAL/IBEAM001`). When placing windows (`window004.mdl`), signs, or trim on walls with openings, compute the doorway interval (`opening_center ± opening_width / 2`) so props sit flush on solid wall bays instead of floating inside open doorways.

## 3. Author the Map Script

Create `maps/<name>.py` exporting `def build() -> VMFMap:` with no import side effects:

- Seal the entire playable volume with `m.add_skybox_shell(mins=..., maxs=...)`.
- Add lighting (`m.add_sun(...)` and/or indoor `m.add_light(...)`).
- Add spawns (`m.add_spawn_room("red", ...)` / `m.add_spawn_room("blu", ...)` or `m.add_team_spawn(...)`).
- For **Payload maps (1–8 checkpoints)**, use `m.add_payload_system(path_points=..., checkpoints=..., cart_style="lilchewchew" | "bomb")` and `m.add_wall_with_opening(...)` for arches/tunnels (leave at least `256×256` HU clearance for Lil' Chew Chew, plus ~340 HU behind `path_points[0]` for its articulated Frontier riding flatbed!). Sharp horizontal turns are automatically smoothed into Bezier curves with 3D steel rails.
- Ensure every entity origin sits strictly **inside** the sealed world shell.
- Keep `mins < maxs` on all boxes and ramps (`m.add_box`, `m.add_ramp`).
- **Seal outer perimeter corners cleanly & player-clip every non-playable high surface:** Use sheer full-height canyon perimeter walls (avoid narrow stepped mid-height ledges that form unintended spawn-to-spawn flank paths), seal all 4 corners flush, and cap every non-playable mesa, rim wall, spawn roof, shed roof, overhead archway, and tunnel roof with `TOOLS/TOOLSPLAYERCLIP` up to the skybox ceiling (`Z = skybox_max`). Always regenerate `.nav` (`maps nav --force`) afterward and verify `0` nav areas appear on unplayable cliff tops or roofs.
- **Zero inescapable pits & zero dead pockets:** Every recessed floor, trench, underpass, or edge crack around elevated spawns/plateaus must either be (a) filled solid with rock/foundation brushes, (b) given unobstructed exit ramp(s) verified not to overlap neighboring solid brushes or blocking props, or (c) fitted with a lethal `trigger_hurt` (`damage="1000"`, `damagetype="32"`, `spawnflags="1"`) if it is an intentional death/bomb pit.

## 4. Fast 3D Preview & Pin-Driven Visual Audit (`#12`)

Before (and alongside) compiling in TF2, inspect geometry, prop grounding, corner seals, and pits interactively in the local 3D WebGL previewer:

```powershell
# Live 127.0.0.1 WebGL studio with file-watch auto-reload & persistent Agent Pins
.\.venv\Scripts\tf2-forge.exe preview maps/<name>.py

# Export a self-contained offline HTML snapshot (works on .py, .vmf, or stock Valve .bsp maps)
.\.venv\Scripts\tf2-forge.exe preview maps/<name>.py --export build/preview/<name>.html
```

- When the user drops pins in the previewer, they are saved to `build/preview/<name>.notes.json` **along with the user's exact camera POV** (`camera: {mode, pos, yaw, pitch}`).
- Always inspect pinned spots visually in **Textured mode** (`?textured=1&pin=<pin_id>` or hotkey `T`, plus `?look=ex,ey,ez,tx,ty,tz` / `?cam=x,y,z,yaw,pitch`) in headless Chrome before and after editing — never guess whether a prop is floating, buried, or intersecting from coordinates alone.

## 5. Validate & Compile (Proof Loop)

Always run with `--check-assets --json`:

```powershell
.\.venv\Scripts\tf2-forge.exe maps build maps/<name>.py --profile fast --check-assets --json
```

If `ok` is `false`, inspect `diagnostics`, `leak_points`, and each stage's `log_path`:
- `ASSET_NOT_IN_CATALOG` / `ASSET_MISSING_SKYBOX` → replace with a verified asset from Step 2.
- `COMPILE_LEAK` → check `leak_points` (last point is the leaking entity; first point is in the void) and enclose it with world brushes (`add_skybox_shell` / `add_box`).
- `VMF_DEGENERATE_PLANE` / `VMF_INVERTED_FACE` → fix non-positive box extents (`mins < maxs`).
- `TF2_BROKEN_*_LINK` → fix mismatched `targetname` on resupply/visualizer/capture entities.

Re-run `maps build --check-assets --json` until `ok: true`, `leak_points: []`, and a non-empty `artifacts.bsp_path` is produced.

## 6. Install, Nav Mesh & Hot-Reload in TF2 (Only When Requested)

Do **not** install into `tf/maps/` unless the user asked to install or play the map:

```powershell
# Compile, safely replace .bsp (auto-disconnects if TF2 is running), and load/reload
.\.venv\Scripts\tf2-forge.exe play maps/<name>.py --check-assets --bots 6 --difficulty normal

# Generate & verify the TF2 .nav navigation mesh automatically (re-run with --force after geometry changes!)
.\.venv\Scripts\tf2-forge.exe maps nav maps/<name>.py --launch --force --json
```

Note: Whenever you change playable floors, ramps, or pits, regenerate the `.nav` mesh (`maps nav --force`) so bots learn newly opened flanks and filled pits.

## 7. Visual Debugging (When TF2 Is Running)

When TF2 is running on the map, you can visually inspect any viewpoint or the user's current view directly:

```powershell
# Screenshot of where the user is currently looking (+ observed getpos coordinates)
.\.venv\Scripts\tf2-forge.exe capture current --json

# Screenshot from exact Hammer coordinates aiming at a point (leaves player in spectator)
.\.venv\Scripts\tf2-forge.exe capture shot --pos 0 -550 320 --look-at 0 0 96 --json

# Scripted orbit, track tour, or 60 FPS live/startmovie video (.mp4 via ffmpeg)
.\.venv\Scripts\tf2-forge.exe capture video --orbit 0 0 96 --radius 650 --height 320 --frames 36 --fps 15 --json
.\.venv\Scripts\tf2-forge.exe capture video --mode realtime --duration 10 --fps 60 --pos -420 -1120 280 --look-at -120 -640 96 --drive-cart 3 --no-hud --json
.\.venv\Scripts\tf2-forge.exe capture video --mode startmovie --duration 6 --fps 60 --pos 640 -260 320 --look-at 256 160 140 --drive-cart 3 --no-hud --json

# Full-map 60 FPS Payload capping proof (chase), broadcast cuts (director), or 4-direction surround views (custom or stock Valve maps)
.\.venv\Scripts\tf2-forge.exe capture payload-run maps/<pl_map>.py --camera chase --timescale 2 --json
.\.venv\Scripts\tf2-forge.exe capture payload-run pl_frontier_final --camera surround --timescale 4 --json
```
