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
- Full KOTH + spawns + resupply showcase: `maps/koth_forge_arena.py`

## 2. Pick Verified Assets First

Never invent material, skybox, or prop paths from memory. Query your local TF2 catalog:

```powershell
# Find materials (pass Hammer shorthand like `CONCRETE/CONCRETEFLOOR002` in scripts)
.\.venv\Scripts\tf2-forge.exe assets search "concrete floor" --kind material --limit 10 --json

# Find skyboxes (drop the `up.vmt` suffix and `materials/skybox/` prefix for `skyname=`)
.\.venv\Scripts\tf2-forge.exe assets search "materials/skybox/*up.vmt" --kind material --limit 10 --json

# Find models and check Hammer-unit bounding boxes before placing them
.\.venv\Scripts\tf2-forge.exe assets search "2fort crate" --kind model --limit 10 --json
.\.venv\Scripts\tf2-forge.exe assets info models/props_2fort/miningcrate001.mdl --json
```

## 3. Author the Map Script

Create `maps/<name>.py` exporting `def build() -> VMFMap:` with no import side effects:

- Seal the entire playable volume with `m.add_skybox_shell(mins=..., maxs=...)`.
- Add lighting (`m.add_sun(...)` and/or indoor `m.add_light(...)`).
- Add spawns (`m.add_spawn_room("red", ...)` / `m.add_spawn_room("blu", ...)` or `m.add_team_spawn(...)`).
- Ensure every entity origin sits strictly **inside** the sealed world shell.
- Keep `mins < maxs` on all boxes and ramps (`m.add_box`, `m.add_ramp`).

## 4. Validate & Compile (Proof Loop)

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

## 5. Install & Hot-Reload in TF2 (Only When Requested)

Do **not** install into `tf/maps/` unless the user asked to install or play the map:

```powershell
# Compile, safely replace .bsp (auto-disconnects if TF2 is running), and load/reload
.\.venv\Scripts\tf2-forge.exe play maps/<name>.py --check-assets --bots 6 --difficulty normal
```

Note: If `NAV_MISSING` or `NAV_POSSIBLY_STALE` is reported when using `--bots`, generate the nav mesh once inside TF2 console (`sv_cheats 1; nav_generate`).
