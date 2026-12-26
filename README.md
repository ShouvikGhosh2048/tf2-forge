# TF2 Forge

Unified creator toolkit and sandbox for **Team Fortress 2**. See [ideas.md](ideas.md) for the roadmap and status tracker, and [AGENTS.md](AGENTS.md) for agent workflow guidelines.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

## Make a map with one agent

For the full workflow, run `python -m pip install -e ".[studio]"` in the activated environment. The core package still works without these extras. Offline review uses your installed TF2 assets and an OpenGL context. The compiler needs the local Source tools.

Give Neon a brief like this, replacing the site and scope with your own.

> Use tf2-map-workflow and tf2-payload-maps to build an original two-point Payload map around a flooded dry mill. Make the wheel pit change how both teams approach the second fight. Study two relevant shipped fights, design the site before looking at example code, then build and light it. Compare the weakest player view before and after a structural revision. Run the deep checks and finish a playtest candidate. Show the views, report and remaining playtest questions. Stay offline.

For an available local testing session, replace the last sentence with “Run the assisted round and unassisted bot opening in TF2 on that exact build.” This will take over the local game. See the [live procedure](.agents/skills/tf2-map-workflow/references/live.md).

The [workflow](.agents/skills/tf2-map-workflow/SKILL.md) covers commands and evidence. The [Payload design guide](.agents/skills/tf2-payload-maps/SKILL.md) teaches how to choose a site, read a fight and revise a weak view. The [construction kit](docs/map-kit.md) handles repeated geometry and stage wiring. [Workflow notes](docs/map-workflow.md) explain which checks to run, what they miss and how the live experiments informed them.

Try a short cycle with the two-point mechanics course. Open the files listed in the review result.

```powershell
tf2-forge maps check maps/pl_forge_quarry.py --profile fast --deep --brief --json
tf2-forge maps review build/checks/pl_forge_quarry/fast/latest.json --preset all --brief --json
```

## Asset & VPK Explorer (`#1`)

Reads directly from your local TF2 `*_dir.vpk` archives (plus `hl2/` shared VPKs, `tf/maps/`, and `tf/custom/`) with no static JSON cache needed.

```powershell
# Inspect detected TF2 install, VPKs, and compiler tools
tf2-forge env

# Summary counts across all TF2 assets
tf2-forge assets stats

# Search props, materials, textures, sounds, scripts (supports multi-term, globs, --regex)
tf2-forge assets search "2fort crate" --kind model
tf2-forge assets search "concrete wall" --kind material --limit 20

# Inspect metadata (.mdl Hammer-unit bounding box, .vtf resolution/format, .vmt shader/params)
tf2-forge assets info models/props_2fort/miningcrate001.mdl
tf2-forge assets info concrete/concretewall001a

# Extract skybox, sun lighting, LightmappedGeneric brush materials, and static props from any TF2 map
tf2-forge assets from-map pl_upward --query wall
tf2-forge assets from-map ctf_2fort --json

# Verify asset paths exist (exits non-zero if any are missing)
tf2-forge assets check models/props_2fort/miningcrate001.mdl concrete/concretewall001a tools/toolsnodraw
```

## Programmatic Map Builder, Compiler & Hot-Reload (`#2` + basic `#4`)

Author maps in Python (`maps/<name>.py` exporting `def build() -> VMFMap:`), validate structure and catalog assets, compile cleanly into `build/<name>/`, and launch or hot-reload in TF2 without restarting the game.

```powershell
# List map scripts in maps/
tf2-forge maps list

# Validate structure + mounted TF2/HL2/custom assets
tf2-forge maps validate maps/koth_forge_arena.py --check-assets

# Compile into a clean build/<name>/ folder (profiles: draft, fast, final)
tf2-forge maps build maps/koth_forge_arena.py --profile fast --check-assets

# Compile, install to tf/maps/, and launch (windowed 1280x720 by default) or hot-reload TF2 via -hijack
tf2-forge play maps/koth_forge_arena.py --check-assets
tf2-forge play maps/forge_sandbox.py --bots 6 --difficulty normal
tf2-forge play maps/koth_forge_arena.py --rcon-password forge_dev

# Generate and verify a TF2 .nav navigation mesh so bots navigate custom maps
tf2-forge maps nav maps/koth_forge_arena.py --launch --json
tf2-forge maps nav koth_forge_arena --inspect-only --json
```

## Local Dedicated Server & Source RCON (`#4`)

Manage a local SteamCMD TF2 Dedicated Server (`srcds`, App ID `232250`) and send synchronous console commands over Source RCON (works with both `srcds` and local `tf2-forge play --rcon-password ...`):

```powershell
# Inspect SteamCMD / dedicated server install paths and live RCON status
tf2-forge server status --json

# Install or update TF2 Dedicated Server via SteamCMD (App ID 232250, ~15 GB)
tf2-forge server install

# Compile/sync a map and start a local LAN dedicated server with RCON
tf2-forge server start maps/koth_forge_arena.py --bots 8 --json

# Execute any Source RCON command (uses managed server state or --host/--port/--password)
tf2-forge server rcon status --json
tf2-forge server rcon "tf_bot_quota 10" --host 127.0.0.1 --port 27015 --password forge_dev

# Sync an updated .bsp + .nav and hot-switch maps via RCON changelevel
tf2-forge server sync maps/koth_forge_arena.py --changelevel --json

# Gracefully stop the managed dedicated server via RCON quit
tf2-forge server stop --json
```

Starter references:
- [maps/forge_sandbox.py](maps/forge_sandbox.py) — minimal quick-run room
- [maps/koth_forge_arena.py](maps/koth_forge_arena.py) — playable KOTH showcase (spawns, resupply lockers, visualizers, ramps, props, pickups, KOTH capture logic)
- [maps/pl_frontier_odyssey.py](maps/pl_frontier_odyssey.py) — 5-point Payload showcase (Frontier's Lil' Chew Chew, two climbs, canyon viaduct, ironworks tunnel, `add_payload_system`)

## Camera & Visual Capture

Capture screenshots, scripted `.mp4` flythroughs, or full **60 FPS** live/in-engine videos directly from TF2:

```powershell
# Screenshot of where the user currently is + observed Hammer coordinates
tf2-forge capture current --json

# Spectator screenshot at exact Hammer coordinates aiming at a target (temporarily hides HUD & restores original value)
tf2-forge capture shot --pos 0 -550 320 --look-at 0 0 96 -o build/captures/mid.jpg

# Scripted camera orbit, linear flythrough, or automatic Payload track tour (.mp4 via ffmpeg)
tf2-forge capture video --follow-map maps/pl_frontier_odyssey.py --frames 60 --fps 12 -o build/captures/tour.mp4
tf2-forge capture video --orbit 0 0 96 --radius 650 --height 320 --frames 36 --fps 15 -o build/captures/orbit.mp4
tf2-forge capture video --from -900 -300 220 --to 900 300 220 --look-at 0 0 96 --frames 36 --fps 15

# Real-time 60 FPS live window recording (optionally driving a Payload cart at 1x-3x cap speed!)
tf2-forge capture video --mode realtime --duration 12 --fps 60 --pos -420 -1120 280 --look-at -120 -640 96 --drive-cart 3 --no-hud

# Deterministic 60 FPS in-engine Source startmovie capture (zero dropped frames, works even if window is obscured)
tf2-forge capture video --mode startmovie --duration 6 --fps 60 --pos 640 -260 320 --look-at 256 160 140 --drive-cart 3 --no-hud

# Full-map 60 FPS Payload capping runs (works on both custom maps and Valve stock maps like pl_frontier_final / pl_odyssey)
tf2-forge capture payload-run pl_frontier_odyssey --camera chase --timescale 2 --json
tf2-forge capture payload-run pl_frontier_odyssey --camera director --timescale 2 --json
tf2-forge capture payload-run pl_frontier_final --camera surround --timescale 4 --json
```

## Live Player Controller

Control a real player in TF2 (`jointeam`, `+forward`/`+jump`, waypoint walking) to verify spawn exits, doorways, and flank ramps:

```powershell
# Verify BLU and RED players can spawn and walk cleanly out of spawn
tf2-forge player test-spawn blu --json
tf2-forge player test-spawn red --json

# Manual movement or multi-waypoint walking
tf2-forge player join blu --class scout
tf2-forge player move forward --duration 2.0 --yaw 0 --json
tf2-forge player walk --to -1400 -1600 0 --to -1100 -1600 0 --json
```

## 2D/3D Web Map & Nav-Mesh Previewer (`#12`)

Inspect `.py` map scripts, `.vmf` layouts, compiled Valve `.bsp` maps (including terrain displacements and `sprp` static props), real TF2 `.nav` meshes (including VPK-packed `.nav` files with bot snag-risk flags), real `.vvd`/`.dx90.vtx` 3D prop meshes, Pointer-Lock Fly Cam (`400 HU/s` Scout speed), 3D surface-snapped Ghost Pins & persistent Agent Iteration Pins (`build/preview/<map>.notes.json`), and live file-watch auto-reload:

```powershell
# Launch live 127.0.0.1 WebGL 2D/3D studio (auto-loads matching .nav from tf/maps/ or VPK)
tf2-forge preview maps/pl_frontier_odyssey.py
tf2-forge preview pl_upward

# Export a 100% self-contained offline HTML snapshot (no server needed)
tf2-forge preview pl_upward --export build/preview/pl_upward.html
tf2-forge preview maps/koth_forge_arena.py --export build/preview/koth_forge_arena.html

# Dump structured scene / nav snag telemetry as JSON
tf2-forge preview maps/pl_frontier_odyssey.py --json
```
